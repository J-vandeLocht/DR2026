package com.example.drretina

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

/** Measures block() and appends (label, ms) to timings. */
fun <T> timed(label: String, timings: MutableList<Pair<String, Long>>, block: () -> T): T {
    val t0 = System.nanoTime()
    val r = block()
    timings.add(label to (System.nanoTime() - t0) / 1_000_000)
    return r
}

/**
 * Shared on-device pipeline (fold-0 checkpoints, ONNX Runtime + OpenCV):
 *
 *   seg: pad-to-square -> resize segSize -> ImageNet normalize -> seg_fold_0.onnx (size read from the model)
 *        -> sigmoid prob mask at frame resolution; postproc = thr 0.5 -> largest CC ->
 *        fitEllipse ("lens" mask) -> square crop (crop_inf.py / eval_cc.py parity)
 *   cls: crop -> resize clsSize -> CLAHE (LAB-L, clip 2.0, tile 8x8, black stays black)
 *        -> ImageNet normalize -> cls_fold_0.onnx -> sigmoid(logit) = informative prob
 *
 * Models are loaded from assets; the int8 variant (*_int8.onnx) is preferred if present.
 */
class Pipeline(private val context: Context) {

    lateinit var ortEnv: OrtEnvironment
        private set
    lateinit var segSession: OrtSession
        private set
    lateinit var clsSession: OrtSession
        private set
    var segSize = 128  // overwritten by inputSizeOf(segSession) at load
        private set
    var clsSize = 128  // overwritten by inputSizeOf(clsSession) at load
        private set

    fun loadModels() {
        if (!OpenCVLoader.initDebug()) throw RuntimeException("OpenCV native init failed (initDebug=false)")
        ortEnv = OrtEnvironment.getEnvironment()
        // ORT 1.20 has no OrtSession(env, path, options) constructor -- use env.createSession
        val segAsset = modelAsset("seg_fold_0.onnx")
        val clsAsset = modelAsset("cls_fold_0.onnx")
        segSession = ortEnv.createSession(assetFilePath(segAsset), OrtSession.SessionOptions())
        clsSession = ortEnv.createSession(assetFilePath(clsAsset), OrtSession.SessionOptions())
        segSize = inputSizeOf(segSession)
        clsSize = inputSizeOf(clsSession)
    }

    /** Force both model input sizes (the exported models are size-agnostic). */
    fun forceInputSize(size: Int) {
        segSize = size
        clsSize = size
    }

    fun loadedModelNames(): String =
        "${modelAsset("seg_fold_0.onnx")} (${segSize}px) · ${modelAsset("cls_fold_0.onnx")} (${clsSize}px)"

    fun close() {
        try { if (::segSession.isInitialized) segSession.close() } catch (_: Exception) {}
        try { if (::clsSession.isInitialized) clsSession.close() } catch (_: Exception) {}
        try { if (::ortEnv.isInitialized) ortEnv.close() } catch (_: Exception) {}
    }

    /** "x.onnx" -> "x_int8.onnx" if that quantized variant exists in assets, else "x.onnx". */
    fun modelAsset(base: String): String {
        val q = base.replace(".onnx", "_int8.onnx")
        return if (context.assets.list("")?.contains(q) == true) q else base
    }

    fun assetFilePath(name: String): String {
        val f = File(context.filesDir, name)
        // always re-copy: a stale file from a previous model version must not win
        context.assets.open(name).use { input -> FileOutputStream(f).use { out -> input.copyTo(out) } }
        return f.absolutePath
    }

    /** Input spatial size S of the [1,3,S,S] ONNX input named "input". */
    private fun inputSizeOf(session: OrtSession): Int {
        val info = session.inputInfo["input"]!!.info
        val shape = (info as ai.onnxruntime.TensorInfo).shape
        return shape[2].toInt()
    }

    // ---- seg ---------------------------------------------------------------

    /** Full seg forward on a BGR frame -> prob mask (CV_32FC1) at the frame's own h x w. */
    fun segProbMat(bgr: Mat): Mat {
        val (sq, yOff, xOff, side) = padToSquare(bgr)
        val logits = runOnnx(segSession, bgrToOnnxTensor(sq, segSize))
        val prob = FloatArray(segSize * segSize) { i -> sigmoid(logits[i]) }
        val probMat = Mat(segSize, segSize, CvType.CV_32FC1)
        probMat.put(0, 0, prob)
        val full = Mat()
        Imgproc.resize(probMat, full, Size(side.toDouble(), side.toDouble()))
        return full.submat(Rect(xOff, yOff, bgr.cols(), bgr.rows()))
    }

    /** thr 0.5 -> largest connected component -> cv2.fitEllipse lens mask (CV_8UC1 0/1). */
    fun ellipseMaskFromProb(frameProb: Mat): Mat {
        val bin = Mat()
        Core.compare(frameProb, Scalar(0.5), bin, Core.CMP_GT)
        val bin01 = Mat()
        bin.convertTo(bin01, CvType.CV_8UC1, 1.0 / 255.0)
        return fitEllipseOnCc(bin01)
    }

    /** Square crop around the mask bbox, black padding outside the frame (crop_and_pad). */
    fun cropFromMask(bgr: Mat, mask: Mat): Mat {
        val nz = MatOfPoint()
        Core.findNonZero(mask, nz)
        if (nz.empty()) return Mat.zeros(clsSize, clsSize, CvType.CV_8UC3)
        var x1 = Int.MAX_VALUE; var x2 = 0; var y1 = Int.MAX_VALUE; var y2 = 0
        for (p in nz.toArray()) {
            if (p.x < x1) x1 = p.x.toInt()
            if (p.x > x2) x2 = p.x.toInt()
            if (p.y < y1) y1 = p.y.toInt()
            if (p.y > y2) y2 = p.y.toInt()
        }
        val x2e = x2 + 1; val y2e = y2 + 1
        val masked = Mat()
        Core.bitwise_and(bgr, bgr, masked, mask)
        return cropAndPad(masked, (x1 + x2e) / 2.0, (y1 + y2e) / 2.0, max(x2e - x1, y2e - y1))
    }

    // ---- cls ---------------------------------------------------------------

    /** cls_val_transforms preprocessing + forward; returns sigmoid(logit). */
    fun clsProb(cropBgr: Mat): Float {
        val logits = runOnnx(clsSession, clsPrepTensor(cropBgr))
        return sigmoid(logits[0])
    }

    /** cls input prep: resize clsSize, CLAHE on LAB-L (clip 2.0, tile 8x8, black stays black),
     *  ImageNet normalize -> NCHW OnnxTensor. */
    fun clsPrepTensor(cropBgr: Mat): OnnxTensor {
        val rgb = Mat()
        Imgproc.cvtColor(cropBgr, rgb, Imgproc.COLOR_BGR2RGB)
        val resized = Mat()
        Imgproc.resize(rgb, resized, Size(clsSize.toDouble(), clsSize.toDouble()))

        val ch = ArrayList<Mat>()
        Core.split(resized, ch)
        val maxc = Mat()
        Core.max(ch[0], ch[1], maxc)
        Core.max(maxc, ch[2], maxc)
        val valid = Mat()
        Core.compare(maxc, Scalar(0.0), valid, Core.CMP_GT)
        val invalid = Mat()
        Core.bitwise_not(valid, invalid)

        val lab = Mat()
        // OpenCV 4.x Java bindings use COLOR_RGB2Lab / COLOR_Lab2RGB (45 / 57);
        // the ALL-CAPS names only exist in the Python bindings
        Imgproc.cvtColor(resized, lab, Imgproc.COLOR_RGB2Lab)
        val labCh = ArrayList<Mat>()
        Core.split(lab, labCh)
        Imgproc.createCLAHE(2.0, Size(8.0, 8.0)).apply(labCh[0], labCh[0])
        val merged = Mat()
        Core.merge(labCh, merged)
        val out = Mat()
        Imgproc.cvtColor(merged, out, Imgproc.COLOR_Lab2RGB)
        out.setTo(Scalar(0.0, 0.0, 0.0), invalid) // keep black pixels black (apply_clahe_cv2)
        return rgbToOnnxTensor(out)
    }

    // ---- ONNX / tensors ----------------------------------------------------

    fun runOnnx(session: OrtSession, input: OnnxTensor): FloatArray {
        val name = session.inputNames.iterator().next()
        val results = session.run(mapOf(name to input))
        val value = results[0].value
        results.close()
        return flattenFloat(value)
    }

    private fun flattenFloat(v: Any?): FloatArray = when (v) {
        is FloatArray -> v
        is Float -> floatArrayOf(v)
        is Array<*> -> v.flatMap { flattenFloat(it).toList() }.toFloatArray()
        else -> throw IllegalStateException("unexpected tensor value: ${v?.javaClass}")
    }

    /** BGR mat -> resized to [size]x[size], RGB, /255, ImageNet-normalized, NCHW OnnxTensor. */
    fun bgrToOnnxTensor(bgr: Mat, size: Int): OnnxTensor {
        val resized = Mat()
        Imgproc.resize(bgr, resized, Size(size.toDouble(), size.toDouble()))
        val rgb = Mat()
        Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_BGR2RGB)
        return rgbToOnnxTensor(rgb)
    }

    private fun rgbToOnnxTensor(rgb: Mat): OnnxTensor {
        val f = Mat()
        rgb.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0)
        Core.subtract(f, Scalar(0.485, 0.456, 0.406), f)
        Core.divide(f, Scalar(0.229, 0.224, 0.225), f)
        val n = f.rows() * f.cols()
        val hwc = FloatArray(n * 3)
        f.get(0, 0, hwc)
        val chw = FloatArray(n * 3)
        for (c in 0..2) for (i in 0 until n) chw[c * n + i] = hwc[i * 3 + c]
        return OnnxTensor.createTensor(
            ortEnv, FloatBuffer.wrap(chw),
            longArrayOf(1, 3, f.rows().toLong(), f.cols().toLong())
        )
    }

    // ---- OpenCV postproc helpers (mirror crop_inf.py / eval_cc.py) ----------

    data class Padded(val sq: Mat, val yOff: Int, val xOff: Int, val side: Int)

    fun padToSquare(bgr: Mat): Padded {
        val h = bgr.rows(); val w = bgr.cols()
        val side = max(h, w)
        val sq = Mat.zeros(side, side, CvType.CV_8UC3)
        val yOff = (side - h) / 2; val xOff = (side - w) / 2
        bgr.copyTo(sq.submat(Rect(xOff, yOff, w, h)))
        return Padded(sq, yOff, xOff, side)
    }

    private fun largestCc(bin01: Mat): Mat {
        val labels = Mat(); val stats = Mat(); val centroids = Mat()
        val n = Imgproc.connectedComponentsWithStats(bin01, labels, stats, centroids, 4, CvType.CV_32S)
        if (n <= 1) return Mat.zeros(bin01.size(), CvType.CV_8UC1)
        var best = 1
        for (i in 1 until n) {
            if (stats.get(i, Imgproc.CC_STAT_AREA)[0] > stats.get(best, Imgproc.CC_STAT_AREA)[0]) best = i
        }
        val cc = Mat()
        Core.compare(labels, Scalar(best.toDouble()), cc, Core.CMP_EQ)
        cc.convertTo(cc, CvType.CV_8UC1, 1.0 / 255.0)
        return cc
    }

    fun fitEllipseOnCc(bin01: Mat): Mat {
        val cc = largestCc(bin01)
        if (Core.countNonZero(cc) == 0) return Mat.zeros(bin01.size(), CvType.CV_8UC1)
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(cc, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
        if (contours.isEmpty()) return cc
        var contour = contours[0]
        var bestArea = Imgproc.contourArea(contour)
        for (c in contours) {
            val a = Imgproc.contourArea(c)
            if (a > bestArea) { bestArea = a; contour = c }
        }
        if (contour.total() < 5) return cc
        val ellipse = Imgproc.fitEllipse(MatOfPoint2f(*contour.toArray()))
        val out = Mat.zeros(cc.size(), CvType.CV_8UC1)
        val axes = Size(
            max(1, (ellipse.size.width / 2).roundToInt()).toDouble(),
            max(1, (ellipse.size.height / 2).roundToInt()).toDouble()
        )
        Imgproc.ellipse(
            out,
            Point(ellipse.center.x.roundToInt().toDouble(), ellipse.center.y.roundToInt().toDouble()),
            axes, ellipse.angle, 0.0, 360.0, Scalar(1.0), -1
        )
        return out
    }

    fun cropAndPad(src: Mat, cx: Double, cy: Double, size: Int): Mat {
        val h = src.rows(); val w = src.cols()
        val half = size / 2
        val x1 = (cx - half).toInt(); val y1 = (cy - half).toInt()
        val x2 = x1 + size; val y2 = y1 + size
        val canvas = Mat.zeros(size, size, src.type())
        val sx1 = max(0, x1); val sy1 = max(0, y1)
        val sx2 = minOf(w, x2); val sy2 = minOf(h, y2)
        if (sx2 > sx1 && sy2 > sy1) {
            src.submat(Rect(sx1, sy1, sx2 - sx1, sy2 - sy1))
                .copyTo(canvas.submat(Rect(sx1 - x1, sy1 - y1, sx2 - sx1, sy2 - sy1)))
        }
        return canvas
    }

    // ---- bitmap helpers ------------------------------------------------------

    fun bitmapToBgr(b: Bitmap): Mat {
        val rgba = Mat()
        Utils.bitmapToMat(b, rgba)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        return bgr
    }

    fun bgrToBitmap(m: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(m, rgba, Imgproc.COLOR_BGR2RGBA)
        val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, b)
        return b
    }

    /** Green semi-transparent overlay on the mask pixels, for display only. */
    fun maskOverlay(bitmap: Bitmap, mask: Mat, color: Int): Bitmap {
        val w = bitmap.width; val h = bitmap.height
        val orig = IntArray(w * h)
        bitmap.getPixels(orig, 0, w, 0, 0, w, h)
        val mb = ByteArray(w * h)
        mask.get(0, 0, mb)
        val gr = (color shr 16) and 0xFF; val gg = (color shr 8) and 0xFF; val gb = color and 0xFF
        val a = 0.35f
        val out = IntArray(w * h)
        for (i in out.indices) {
            val p = orig[i]
            if (mb[i] != 0.toByte()) {
                val r = ((1 - a) * ((p shr 16) and 0xFF) + a * gr).toInt()
                val g = ((1 - a) * ((p shr 8) and 0xFF) + a * gg).toInt()
                val b = ((1 - a) * (p and 0xFF) + a * gb).toInt()
                out[i] = 0xFF000000.toInt() or (r shl 16) or (g shl 8) or b
            } else {
                out[i] = p
            }
        }
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(out, 0, w, 0, 0, w, h)
        return bmp
    }

    fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))
}

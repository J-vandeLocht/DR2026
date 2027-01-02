package com.example.drretina

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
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
 *        fitEllipse ("lens" mask) -> square crop (preproc_experiments/crops.py / masks.py)
 *   cls: crop -> resize clsSize -> CLAHE (LAB-L, clip 2.0, tile 8x8, black stays black)
 *        -> ImageNet normalize -> cls_fold_0.onnx -> sigmoid(logit) = informative prob
 *
 *   early ROI: pad-to-square -> resize + CLAHE -> ImageNet normalize ->
 *        early_roi_b0_128.onnx -> normalized cx/cy/rx/ry + informative logit.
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
    lateinit var directSession: OrtSession
        private set
    var modelOption = ModelOption.TWO_STAGE
        private set
    var directSize = 128
        private set
    var segSize = 128  // overwritten by inputSizeOf(segSession) at load
        private set
    var clsSize = 128  // overwritten by inputSizeOf(clsSession) at load
        private set
    private val clahe by lazy { Imgproc.createCLAHE(2.0, Size(8.0, 8.0)) }

    fun loadModels(expectedInputSize: Int) {
        if (!OpenCVLoader.initDebug()) throw VideoError.OpenCVInitFailed()
        AppLog.optimization("OpenCV native libraries loaded successfully")
        ortEnv = OrtEnvironment.getEnvironment()
        modelOption = ModelOption.load(context)
        when (modelOption) {
            ModelOption.TWO_STAGE -> loadTwoStageModels(expectedInputSize)
            ModelOption.EARLY_ROI -> loadEarlyRoiModel(expectedInputSize)
        }
    }

    private fun loadTwoStageModels(expectedInputSize: Int) {
        val segAsset = modelAsset("seg_fold_0.onnx")
        val clsAsset = modelAsset("cls_fold_0.onnx")

        // Verify assets exist before attempting to load — fail with a clear message.
        val assetList = context.assets.list("")?.toList() ?: emptyList()
        if (segAsset !in assetList) throw VideoError.ModelMissing(segAsset)
        if (clsAsset !in assetList) throw VideoError.ModelMissing(clsAsset)

        // Log which model variants are being used (int8 quantized vs fp32).
        if (segAsset.contains("_int8")) {
            AppLog.optimization("seg model: using int8 quantized variant ($segAsset)")
        } else {
            AppLog.log("seg model: using fp32 variant ($segAsset) — no int8 variant found")
        }
        if (clsAsset.contains("_int8")) {
            AppLog.optimization("cls model: using int8 quantized variant ($clsAsset)")
        } else {
            AppLog.log("cls model: using fp32 variant ($clsAsset) — no int8 variant found")
        }

        segSession = ortEnv.createSession(assetFilePath(segAsset), OrtSession.SessionOptions())
        clsSession = ortEnv.createSession(assetFilePath(clsAsset), OrtSession.SessionOptions())

        segSize = inputSizeOf(segSession)
        clsSize = inputSizeOf(clsSession)

        // Fail fast if model input size doesn't match what the app expects.
        // No silent override — a wrong input size produces garbage results.
        if (segSize != expectedInputSize) {
            throw VideoError.ModelInputMismatch("seg_fold_0.onnx", segSize, expectedInputSize)
        }
        if (clsSize != expectedInputSize) {
            throw VideoError.ModelInputMismatch("cls_fold_0.onnx", clsSize, expectedInputSize)
        }
        AppLog.log("models loaded: seg=${segSize}px cls=${clsSize}px (expected ${expectedInputSize}px)")
    }

    private fun loadEarlyRoiModel(expectedInputSize: Int) {
        val asset = modelAsset("early_roi_b0_128.onnx")
        if (asset.contains("_int8")) {
            AppLog.optimization("early ROI model: using int8 quantized variant ($asset)")
        } else {
            AppLog.log("early ROI model: using fp32 variant ($asset)")
        }
        directSession = ortEnv.createSession(assetFilePath(asset), OrtSession.SessionOptions())
        directSize = inputSizeOf(directSession)
        segSize = directSize
        clsSize = directSize
        if (directSize != expectedInputSize) {
            throw VideoError.ModelInputMismatch(asset, directSize, expectedInputSize)
        }
        AppLog.log("early ROI model loaded: ${directSize}px (expected ${expectedInputSize}px)")
    }

    fun loadedModelNames(): String = when (modelOption) {
        ModelOption.TWO_STAGE ->
            "${modelAsset("seg_fold_0.onnx")} (${segSize}px) · ${modelAsset("cls_fold_0.onnx")} (${clsSize}px)"
        ModelOption.EARLY_ROI -> "${modelAsset("early_roi_b0_128.onnx")} (${directSize}px)"
    }

    fun close() {
        try { if (::segSession.isInitialized) segSession.close() } catch (_: Exception) {}
        try { if (::clsSession.isInitialized) clsSession.close() } catch (_: Exception) {}
        try { if (::directSession.isInitialized) directSession.close() } catch (_: Exception) {}
        try { if (::ortEnv.isInitialized) ortEnv.close() } catch (_: Exception) {}
    }

    /**
     * "x.onnx" -> "x_int8.onnx" if that quantized variant exists in assets, else "x.onnx".
     * Throws [VideoError.ModelMissing] if neither variant exists.
     */
    fun modelAsset(base: String): String {
        val q = base.replace(".onnx", "_int8.onnx")
        val assetList = context.assets.list("")?.toList() ?: emptyList()
        return when {
            q in assetList -> q
            base in assetList -> base
            else -> throw VideoError.ModelMissing(base)
        }
    }

    fun assetFilePath(name: String): String {
        val f = File(context.filesDir, name)
        // always re-copy: a stale file from a previous model version must not win
        context.assets.open(name).use { input -> FileOutputStream(f).use { out -> input.copyTo(out) } }
        return f.absolutePath
    }

    /** Input spatial size S of the [1,3,S,S] ONNX input named "input". */
    private fun inputSizeOf(session: OrtSession): Int {
        val inputInfo = session.inputInfo["input"]
            ?: throw VideoError.AnalysisFailed(
                IllegalStateException("ONNX model has no input named 'input'. Available: ${session.inputInfo.keys}")
            )
        val shape = (inputInfo.info as ai.onnxruntime.TensorInfo).shape
        if (shape.size != 4) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("Expected 4D input shape [1,3,H,W], got ${shape.toList()}")
            )
        }
        if (shape[2] != shape[3]) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("Expected square input [1,3,S,S], got ${shape.toList()}")
            )
        }
        return shape[2].toInt()
    }

    // ---- seg ---------------------------------------------------------------

    data class NativeSegProbability(
        val probability: Mat,
        val yOff: Int,
        val xOff: Int,
        val side: Int,
    )

    fun segProbNative(bgr: Mat): NativeSegProbability {
        val (sq, yOff, xOff, side) = padToSquare(bgr)
        val probability = try {
            segProbSquare(sq)
        } finally {
            sq.release()
        }
        return NativeSegProbability(probability, yOff, xOff, side)
    }

    /** Full seg forward on a BGR frame -> prob mask (CV_32FC1) at the frame's own h x w. */
    fun segProbMat(bgr: Mat): Mat {
        val native = segProbNative(bgr)
        val full = Mat()
        try {
            Imgproc.resize(
                native.probability, full, Size(native.side.toDouble(), native.side.toDouble())
            )
            return full.submat(Rect(native.xOff, native.yOff, bgr.cols(), bgr.rows()))
        } finally {
            native.probability.release()
            full.release()
        }
    }

    fun segProbModelInput(bgr: Mat): Mat {
        if (bgr.rows() != segSize || bgr.cols() != segSize) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException(
                    "seg input must be ${segSize}x${segSize}, got ${bgr.cols()}x${bgr.rows()}"
                )
            )
        }
        return segProbSquare(bgr)
    }

    private fun segProbSquare(sq: Mat): Mat {
        val logits = runOnnx(segSession, bgrToOnnxTensor(sq, segSize))
        val probMat = Mat(segSize, segSize, CvType.CV_32FC1)
        try {
            val prob = FloatArray(segSize * segSize) { i -> sigmoid(logits[i]) }
            probMat.put(0, 0, prob)
            return probMat
        } catch (e: Throwable) {
            probMat.release()
            throw e
        }
    }

    /** thr 0.5 -> largest connected component -> cv2.fitEllipse lens mask (CV_8UC1 0/1). */
    fun ellipseMaskFromProb(frameProb: Mat): Mat = lensPredictionFromProb(frameProb).mask

    fun lensPredictionFromProb(frameProb: Mat): LensPrediction {
        val bin01 = probabilityToBin01(frameProb)
        try {
            return fitEllipseOnCcDetailed(bin01)
        } finally {
            bin01.release()
        }
    }

    fun ellipseParamsFromProb(frameProb: Mat): EllipseParams? {
        val prediction = lensPredictionFromProb(frameProb)
        prediction.mask.release()
        return prediction.params
    }

    private fun probabilityToBin01(frameProb: Mat): Mat {
        val bin = Mat()
        val bin01 = Mat()
        var success = false
        try {
            Core.compare(frameProb, Scalar(0.5), bin, Core.CMP_GT)
            bin.convertTo(bin01, CvType.CV_8UC1, 1.0 / 255.0)
            success = true
            return bin01
        } finally {
            bin.release()
            if (!success) bin01.release()
        }
    }

    data class CropGeometry(val centerX: Double, val centerY: Double, val size: Int)

    fun cropGeometry(mask: Mat): CropGeometry? {
        val nz = MatOfPoint()
        try {
            Core.findNonZero(mask, nz)
            if (nz.empty()) return null
            val bounds = Imgproc.boundingRect(nz)
            return CropGeometry(
                bounds.x + bounds.width / 2.0,
                bounds.y + bounds.height / 2.0,
                max(bounds.width, bounds.height),
            )
        } finally {
            nz.release()
        }
    }

    /** Square crop around the mask bbox, black padding outside the frame (crop_and_pad). */
    fun cropFromMask(bgr: Mat, mask: Mat): Mat {
        val geometry = cropGeometry(mask)
            ?: return Mat.zeros(clsSize, clsSize, CvType.CV_8UC3)
        return cropFromMask(bgr, mask, geometry)
    }

    fun cropFromMask(bgr: Mat, mask: Mat, geometry: CropGeometry): Mat {
        val masked = Mat()
        try {
            Core.bitwise_and(bgr, bgr, masked, mask)
            return cropAndPad(masked, geometry.centerX, geometry.centerY, geometry.size)
        } finally {
            masked.release()
        }
    }

    // ---- cls ---------------------------------------------------------------

    /** cls_val_transforms preprocessing + forward; returns sigmoid(logit). */
    fun clsProb(cropBgr: Mat): Float {
        val logits = runOnnx(clsSession, clsPrepTensor(cropBgr))
        return sigmoid(logits[0])
    }

    /** cls input prep: resize clsSize, CLAHE on LAB-L (clip 2.0, tile 8x8, black stays black),
     *  ImageNet normalize -> NCHW OnnxTensor. */
    fun clsPrepTensor(cropBgr: Mat, interpolation: Int = Imgproc.INTER_LINEAR): OnnxTensor {
        val rgb = Mat()
        val resized = Mat()
        val maxc = Mat()
        val valid = Mat()
        val invalid = Mat()
        val lab = Mat()
        val merged = Mat()
        val out = Mat()
        val ch = ArrayList<Mat>()
        val labCh = ArrayList<Mat>()
        try {
            Imgproc.cvtColor(cropBgr, rgb, Imgproc.COLOR_BGR2RGB)
            Imgproc.resize(
                rgb, resized, Size(clsSize.toDouble(), clsSize.toDouble()),
                0.0, 0.0, interpolation,
            )

            Core.split(resized, ch)
            Core.max(ch[0], ch[1], maxc)
            Core.max(maxc, ch[2], maxc)
            Core.compare(maxc, Scalar(0.0), valid, Core.CMP_GT)
            Core.bitwise_not(valid, invalid)

            Imgproc.cvtColor(resized, lab, Imgproc.COLOR_RGB2Lab)
            Core.split(lab, labCh)
            clahe.apply(labCh[0], labCh[0])
            Core.merge(labCh, merged)
            Imgproc.cvtColor(merged, out, Imgproc.COLOR_Lab2RGB)
            out.setTo(Scalar(0.0, 0.0, 0.0), invalid)
            return rgbToOnnxTensor(out)
        } finally {
            ch.forEach { it.release() }
            labCh.forEach { it.release() }
            rgb.release()
            resized.release()
            maxc.release()
            valid.release()
            invalid.release()
            lab.release()
            merged.release()
            out.release()
        }
    }

    // ---- direct five-output early ROI -------------------------------------

    data class DirectFramePrediction(
        val ellipse: EllipseParams,
        val crop: NormalizedCrop,
        val probability: Float,
    )

    data class DirectAnalysis(
        val ellipse: EllipseParams,
        val probability: Float,
        val mask: Mat,
        val crop: Mat,
    )

    /** Run the single direct model on a square-padded BGR frame. */
    fun directPredictSquare(square: Mat): DirectFramePrediction {
        if (modelOption != ModelOption.EARLY_ROI) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("Direct inference requires the early ROI model option")
            )
        }
        val values = runOnnx(directSession, clsPrepTensor(square, Imgproc.INTER_AREA))
        if (values.size != 5) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("Early ROI ONNX must return five values, got ${values.size}")
            )
        }
        val ellipse = EllipseParams(
            values[0].toDouble(),
            values[1].toDouble(),
            2.0 * values[2].toDouble(),
            2.0 * values[3].toDouble(),
            0.0,
        )
        val mask = Mat.zeros(directSize, directSize, CvType.CV_8UC1)
        try {
            renderNormalizedEllipse(mask, ellipse, directSize, directSize)
            val geometry = cropGeometry(mask) ?: throw VideoError.AnalysisFailed(
                IllegalStateException("Early ROI produced an empty ellipse mask")
            )
            val crop = NormalizedCrop(
                geometry.centerX / directSize,
                geometry.centerY / directSize,
                geometry.size.toDouble() / directSize,
            )
            return DirectFramePrediction(ellipse, crop, sigmoid(values[4]))
        } finally {
            mask.release()
        }
    }

    /** Direct full-frame analysis; the returned crop is for display only. */
    fun directAnalyze(bgr: Mat): DirectAnalysis {
        val padded = padToSquare(bgr)
        val prediction = try {
            directPredictSquare(padded.sq)
        } finally {
            padded.sq.release()
        }
        val ellipse = prediction.ellipse.toNative(padded.side, padded.xOff, padded.yOff)
        val nativeCrop = prediction.crop.toNative(padded.side, padded.xOff, padded.yOff)
        val mask = Mat.zeros(bgr.rows(), bgr.cols(), CvType.CV_8UC1)
        try {
            renderNativeEllipse(mask, ellipse)
            val crop = cropFromMask(
                bgr,
                mask,
                CropGeometry(nativeCrop.centerX, nativeCrop.centerY, nativeCrop.size),
            )
            return DirectAnalysis(ellipse, prediction.probability, mask, crop)
        } catch (error: Throwable) {
            mask.release()
            throw error
        }
    }

    private fun renderNormalizedEllipse(mask: Mat, ellipse: EllipseParams, width: Int, height: Int) {
        Imgproc.ellipse(
            mask,
            Point(ellipse.centerX * width, ellipse.centerY * height),
            Size(
                max(1.0, ellipse.width * width / 2.0),
                max(1.0, ellipse.height * height / 2.0),
            ),
            ellipse.angle, 0.0, 360.0, Scalar(1.0), -1,
        )
    }

    private fun renderNativeEllipse(mask: Mat, ellipse: EllipseParams) {
        Imgproc.ellipse(
            mask,
            Point(ellipse.centerX, ellipse.centerY),
            Size(
                max(1.0, ellipse.width / 2.0),
                max(1.0, ellipse.height / 2.0),
            ),
            ellipse.angle, 0.0, 360.0, Scalar(1.0), -1,
        )
    }

    // ---- ONNX / tensors ----------------------------------------------------

    fun runOnnx(session: OrtSession, input: OnnxTensor): FloatArray {
        try {
            val name = session.inputNames.iterator().next()
            val results = session.run(mapOf(name to input))
            try {
                val tensor = results[0] as? OnnxTensor
                    ?: throw VideoError.AnalysisFailed(
                        IllegalStateException("ONNX output is not a tensor")
                    )
                val buffer = tensor.floatBuffer
                    ?: throw VideoError.AnalysisFailed(
                        IllegalStateException("ONNX output is not a float tensor")
                    )
                val output = FloatArray(buffer.remaining())
                buffer.get(output)
                return output
            } finally {
                results.close()
            }
        } finally {
            input.close()
        }
    }

    /** BGR mat -> resized to [size]x[size], RGB, /255, ImageNet-normalized, NCHW OnnxTensor. */
    fun bgrToOnnxTensor(bgr: Mat, size: Int): OnnxTensor {
        val resized = Mat()
        val rgb = Mat()
        try {
            Imgproc.resize(bgr, resized, Size(size.toDouble(), size.toDouble()))
            Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_BGR2RGB)
            return rgbToOnnxTensor(rgb)
        } finally {
            resized.release()
            rgb.release()
        }
    }

    private fun rgbToOnnxTensor(rgb: Mat): OnnxTensor {
        val rows = rgb.rows()
        val cols = rgb.cols()
        val n = rows * cols
        val hwc = ByteArray(n * 3)
        rgb.get(0, 0, hwc)
        val chw = FloatArray(n * 3)
        for (c in 0..2) {
            val normalized = NORMALIZED_RGB[c]
            var src = c
            val dst = c * n
            for (i in 0 until n) {
                chw[dst + i] = normalized[hwc[src].toInt() and 0xFF]
                src += 3
            }
        }
        return OnnxTensor.createTensor(
            ortEnv, FloatBuffer.wrap(chw),
            longArrayOf(1, 3, rows.toLong(), cols.toLong())
        )
    }

    // ---- OpenCV postproc helpers (mirror preproc_experiments) ---------------

    data class Padded(val sq: Mat, val yOff: Int, val xOff: Int, val side: Int)

    fun padToSquare(bgr: Mat): Padded {
        val h = bgr.rows(); val w = bgr.cols()
        val side = max(h, w)
        val sq = Mat.zeros(side, side, CvType.CV_8UC3)
        val yOff = (side - h) / 2; val xOff = (side - w) / 2
        val roi = sq.submat(Rect(xOff, yOff, w, h))
        try {
            bgr.copyTo(roi)
        } finally {
            roi.release()
        }
        return Padded(sq, yOff, xOff, side)
    }

    private fun largestCc(bin01: Mat): Mat {
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            val n = Imgproc.connectedComponentsWithStats(
                bin01, labels, stats, centroids, 4, CvType.CV_32S
            )
            if (n <= 1) return Mat.zeros(bin01.size(), CvType.CV_8UC1)
            var best = 1
            for (i in 1 until n) {
                if (stats.get(i, Imgproc.CC_STAT_AREA)[0] >
                    stats.get(best, Imgproc.CC_STAT_AREA)[0]
                ) best = i
            }
            val cc = Mat()
            Core.compare(labels, Scalar(best.toDouble()), cc, Core.CMP_EQ)
            cc.convertTo(cc, CvType.CV_8UC1, 1.0 / 255.0)
            return cc
        } finally {
            labels.release()
            stats.release()
            centroids.release()
        }
    }

    fun fitEllipseOnCc(bin01: Mat): Mat = fitEllipseOnCcDetailed(bin01).mask

    data class LensPrediction(val mask: Mat, val params: EllipseParams?)

    private fun fitEllipseOnCcDetailed(bin01: Mat): LensPrediction {
        val cc = largestCc(bin01)
        if (Core.countNonZero(cc) == 0) {
            cc.release()
            return LensPrediction(Mat.zeros(bin01.size(), CvType.CV_8UC1), null)
        }
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        var keepCc = false
        try {
            Imgproc.findContours(
                cc, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE
            )
            if (contours.isEmpty()) {
                keepCc = true
                return LensPrediction(cc, null)
            }
            var contour = contours[0]
            var bestArea = Imgproc.contourArea(contour)
            for (c in contours) {
                val a = Imgproc.contourArea(c)
                if (a > bestArea) { bestArea = a; contour = c }
            }
            if (contour.total() < 5) {
                keepCc = true
                return LensPrediction(cc, null)
            }
            val contour2f = MatOfPoint2f(*contour.toArray())
            val ellipse = try {
                Imgproc.fitEllipse(contour2f)
            } finally {
                contour2f.release()
            }
            val out = Mat.zeros(cc.size(), CvType.CV_8UC1)
            val axes = Size(
                max(1, (ellipse.size.width / 2).roundToInt()).toDouble(),
                max(1, (ellipse.size.height / 2).roundToInt()).toDouble()
            )
            Imgproc.ellipse(
                out,
                Point(
                    ellipse.center.x.roundToInt().toDouble(),
                    ellipse.center.y.roundToInt().toDouble()
                ),
                axes, ellipse.angle, 0.0, 360.0, Scalar(1.0), -1
            )
            val params = EllipseParams(
                ellipse.center.x,
                ellipse.center.y,
                ellipse.size.width,
                ellipse.size.height,
                ellipse.angle,
            ).canonicalized()
            return LensPrediction(out, params)
        } finally {
            contours.forEach { it.release() }
            hierarchy.release()
            if (!keepCc) cc.release()
        }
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
            val srcRoi = src.submat(Rect(sx1, sy1, sx2 - sx1, sy2 - sy1))
            val dstRoi = canvas.submat(Rect(sx1 - x1, sy1 - y1, sx2 - sx1, sy2 - sy1))
            try {
                srcRoi.copyTo(dstRoi)
            } finally {
                srcRoi.release()
                dstRoi.release()
            }
        }
        return canvas
    }

    // ---- bitmap helpers ------------------------------------------------------

    fun bitmapToBgr(b: Bitmap): Mat {
        val rgba = Mat()
        val bgr = Mat()
        try {
            Utils.bitmapToMat(b, rgba)
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
            return bgr
        } finally {
            rgba.release()
        }
    }

    fun bgrToBitmap(m: Mat): Bitmap {
        val rgba = Mat()
        try {
            Imgproc.cvtColor(m, rgba, Imgproc.COLOR_BGR2RGBA)
            val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, b)
            return b
        } finally {
            rgba.release()
        }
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

    private companion object {
        val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        val NORMALIZED_RGB = Array(3) { c ->
            FloatArray(256) { value -> (value / 255f - MEAN[c]) / STD[c] }
        }
    }
}

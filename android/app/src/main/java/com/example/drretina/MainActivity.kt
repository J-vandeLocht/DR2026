package com.example.drretina

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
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

/**
 * On-device DR pre-processing pipeline (prototype, fold-0 checkpoints):
 *
 *   photo -> [seg: unet_b1_768 @ 768] -> largest-CC + ellipse-fit mask -> retina crop
 *         -> [cls: cls_b0_256 @ 256 + CLAHE] -> informative-frame probability
 *
 * Mirrors the server pipeline exactly:
 *   seg input : pad-to-square -> resize 768 -> RGB -> /255 -> ImageNet normalize
 *               (monai_preproc/crop_inf.py seg_input_tensor / transforms.seg_val_transforms)
 *   seg post  : sigmoid -> resize prob to square side -> unpad -> thr 0.5 -> largest CC
 *               -> cv2.fitEllipse on the CC contour -> square crop around the mask bbox
 *               (monai_preproc/crop_inf.py + eval_cc.fit_ellipse_on_cc +
 *                informative_frames/crop_frames.crop_and_pad)
 *   cls input : crop -> resize 256 -> CLAHE (LAB-L, clip 2.0, tile 8x8, black stays black)
 *               -> /255 -> ImageNet normalize (transforms.cls_val_transforms)
 *   cls output: sigmoid(logit) = probability that the frame is informative
 *
 * Models: seg_fold_0.onnx and cls_fold_0.onnx in assets/, exported on the server with
 *   python -m monai_preproc.export_mobile --stage seg --backend onnx --checkpoint .../seg_fold_0.pth
 *   python -m monai_preproc.export_mobile --stage cls --backend onnx --checkpoint .../cls_fold_0.pth
 * Both take a fixed [1,3,S,S] float32 NCHW input named "input" and return "logits".
 */
class MainActivity : AppCompatActivity() {

    private lateinit var ortEnv: OrtEnvironment
    private lateinit var segSession: OrtSession
    private lateinit var clsSession: OrtSession
    private var segSize = 768 // overwritten from the loaded model's input shape
    private var clsSize = 256

    private lateinit var btnPick: Button
    private lateinit var btnPickVideo: Button
    private lateinit var progress: ProgressBar
    private lateinit var txtResult: TextView
    private lateinit var txtTimings: TextView
    private lateinit var imgOriginal: ImageView
    private lateinit var imgOverlay: ImageView
    private lateinit var imgCrop: ImageView
    private lateinit var imgVideoOrig: ImageView
    private lateinit var imgVideoCrop: ImageView
    private lateinit var imgVideoInfo: ImageView

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) runPipeline(uri)
        }
    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) processVideo(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        btnPick = findViewById(R.id.btnPick)
        btnPickVideo = findViewById(R.id.btnPickVideo)
        progress = findViewById(R.id.progressRunning)
        txtResult = findViewById(R.id.txtResult)
        txtTimings = findViewById(R.id.txtTimings)
        imgOriginal = findViewById(R.id.imgOriginal)
        imgOverlay = findViewById(R.id.imgOverlay)
        imgCrop = findViewById(R.id.imgCrop)
        imgVideoOrig = findViewById(R.id.imgVideoOrig)
        imgVideoCrop = findViewById(R.id.imgVideoCrop)
        imgVideoInfo = findViewById(R.id.imgVideoInfo)
        btnPick.setOnClickListener { pickImage.launch("image/*") }
        btnPickVideo.setOnClickListener { pickVideo.launch("video/*") }

        try {
            if (!OpenCVLoader.initDebug()) throw RuntimeException("OpenCV native init failed (initDebug=false)")
            ortEnv = OrtEnvironment.getEnvironment()
            // ORT 1.20 has no OrtSession(env, path, options) constructor -- use env.createSession.
            // Prefer the int8-quantized variant when present in assets (much faster on CPU).
            val segAsset = modelAsset("seg_fold_0.onnx")
            val clsAsset = modelAsset("cls_fold_0.onnx")
            segSession = ortEnv.createSession(assetFilePath(segAsset), OrtSession.SessionOptions())
            clsSession = ortEnv.createSession(assetFilePath(clsAsset), OrtSession.SessionOptions())
            segSize = inputSizeOf(segSession)
            clsSize = inputSizeOf(clsSession)
            txtResult.setText(R.string.ready)
            txtTimings.text = "models: $segAsset (${segSize}px) · $clsAsset (${clsSize}px)"
        } catch (e: Exception) {
            // don't crash: show the cause on screen (models missing from assets? OpenCV native fail?)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = "Startup error: ${e.javaClass.simpleName}: ${e.message}\n" +
                "assets present: ${assets.list("")?.joinToString() ?: "<none>"}"
        }
    }

    // ---------------------------------------------------------------- pipeline

    /** Measures block() and appends (label, ms) to timings. */
    private fun <T> timed(label: String, timings: MutableList<Pair<String, Long>>, block: () -> T): T {
        val t0 = System.nanoTime()
        val r = block()
        timings.add(label to (System.nanoTime() - t0) / 1_000_000)
        return r
    }

    private fun runPipeline(uri: Uri) {
        runOnUiThread {
            setBusy(true)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
            txtResult.setText(R.string.running)
            txtTimings.text = ""
        }
        Thread {
            val timings = mutableListOf<Pair<String, Long>>()
            val wall0 = System.nanoTime()
            try {
                val bitmap = timed("decode image", timings) {
                    BitmapFactory.decodeStream(contentResolver.openInputStream(uri))
                        ?: throw IllegalStateException("could not decode image")
                }
                val frame = timed("bitmap->BGR Mat", timings) { bitmapToBgr(bitmap) }

                // ---- seg stage: pad to square, model at 768 ----
                val (sq, yOff, xOff, side) = timed("pad-to-square", timings) { padToSquare(frame) }
                val segInput = timed("seg prep (resize 768 + normalize + CHW)", timings) {
                    bgrToOnnxTensor(sq, segSize)
                }
                val segLogits = timed("seg ONNX run @768 (CPU)", timings) { runOnnx(segSession, segInput) }
                val prob = FloatArray(segSize * segSize) { i -> sigmoid(segLogits[i]) }

                // map the prob mask back to the original frame (crop_inf.py)
                val h = frame.rows()
                val w = frame.cols()
                val full = timed("prob resize to frame", timings) {
                    val probMat = Mat(segSize, segSize, CvType.CV_32FC1)
                    probMat.put(0, 0, prob)
                    val f = Mat()
                    Imgproc.resize(probMat, f, Size(side.toDouble(), side.toDouble()))
                    f
                }
                val bin01 = timed("thr 0.5", timings) {
                    val frameProb = full.submat(Rect(xOff, yOff, w, h))
                    val bin = Mat()
                    Core.compare(frameProb, Scalar(0.5), bin, Core.CMP_GT) // 255 where prob > 0.5
                    val b = Mat()
                    bin.convertTo(b, CvType.CV_8UC1, 1.0 / 255.0)
                    b
                }

                // largest CC + ellipse fit = the mask used for the cls crops
                val mask = timed("largest CC + fitEllipse", timings) { fitEllipseOnCc(bin01) }
                val nz = MatOfPoint()
                Core.findNonZero(mask, nz)
                if (nz.empty()) {
                    runOnUiThread {
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                        txtResult.setText(R.string.no_retina)
                    }
                    return@Thread
                }
                var x1 = Int.MAX_VALUE; var x2 = 0; var y1 = Int.MAX_VALUE; var y2 = 0
                for (p in nz.toArray()) {
                    if (p.x < x1) x1 = p.x.toInt()
                    if (p.x > x2) x2 = p.x.toInt()
                    if (p.y < y1) y1 = p.y.toInt()
                    if (p.y > y2) y2 = p.y.toInt()
                }
                val x2e = x2 + 1; val y2e = y2 + 1
                val crop = timed("mask+crop", timings) {
                    val masked = Mat()
                    Core.bitwise_and(frame, frame, masked, mask)
                    cropAndPad(masked, (x1 + x2e) / 2.0, (y1 + y2e) / 2.0, max(x2e - x1, y2e - y1))
                }

                // ---- cls stage: crop -> 256 + CLAHE -> informative prob ----
                val clsInput = timed("cls prep (resize 256 + CLAHE + normalize)", timings) {
                    clsPrepTensor(crop)
                }
                val clsLogits = timed("cls ONNX run @256 (CPU)", timings) { runOnnx(clsSession, clsInput) }
                val clsProb = sigmoid(clsLogits[0])

                val outBitmaps = timed("output bitmaps (crop + overlay)", timings) {
                    Pair(bgrToBitmap(crop), maskOverlay(bitmap, mask))
                }
                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                runOnUiThread {
                    setBusy(false)
                    imgOriginal.setImageBitmap(bitmap)
                    imgOverlay.setImageBitmap(outBitmaps.second)
                    imgCrop.setImageBitmap(outBitmaps.first)
                    txtResult.text = "Informative frame: %.1f %%".format(clsProb * 100)
                    txtResult.setTextColor(
                        ContextCompat.getColor(this, if (clsProb >= 0.5) R.color.good else R.color.bad)
                    )
                    txtTimings.text = timings.joinToString("\n") { "${it.first}:  ${it.second} ms" } +
                        "\ntotal:  $wallMs ms"
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.message}"
                }
            }
        }.start()
    }

    private fun setBusy(busy: Boolean) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnPick.isEnabled = !busy
    }

    /** Green semi-transparent overlay on the mask pixels, for display only. */
    private fun maskOverlay(bitmap: Bitmap, mask: Mat): Bitmap {
        val w = bitmap.width; val h = bitmap.height
        val orig = IntArray(w * h)
        bitmap.getPixels(orig, 0, w, 0, 0, w, h)
        val mb = ByteArray(w * h)
        mask.get(0, 0, mb)
        val green = ContextCompat.getColor(this, R.color.mask_green)
        val gr = (green shr 16) and 0xFF; val gg = (green shr 8) and 0xFF; val gb = green and 0xFF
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

    // ---------------------------------------------------------------- video
    //
    // Whole-mp4 mode (first MAX_VIDEO_SECONDS seconds, original fps):
    //   top card    : original video + interpolated seg mask overlay
    //   middle card : cropped video (crop from the interpolated mask, per frame)
    //   bottom card : informative-only clip (cropped frames with cls prob >= 0.5)
    // seg runs once per second; between seconds the per-second prob masks are
    // interpolated linearly per frame: m(t) = (1-a)*mask_k + a*mask_{k+1}.

    private fun acc(label: String, sums: MutableMap<String, Long>, counts: MutableMap<String, Int>, t0nano: Long) {
        sums[label] = (sums[label] ?: 0L) + (System.nanoTime() - t0nano) / 1_000_000
        counts[label] = (counts[label] ?: 0) + 1
    }

    private fun processVideo(uri: Uri) {
        runOnUiThread {
            setBusy(true)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
            txtResult.setText(R.string.running)
            txtTimings.text = ""
        }
        Thread {
            val wall0 = System.nanoTime()
            try {
                val retriever = MediaMetadataRetriever()
                retriever.setDataSource(this, uri)
                val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                val fps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                    ?.toFloatOrNull()?.takeIf { it > 0f } ?: 30f
                val probe = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                val fw = probe?.width ?: 1080
                val fh = probe?.height ?: 1920
                val workW = fw / 2
                val workH = fh / 2 // working resolution for masks/crops
                val dispW = DISP_W
                val dispH = (fh * dispW / fw.toDouble()).roundToInt()
                val nSec = ((durMs / 1000) + 1).toInt().coerceIn(1, MAX_VIDEO_SECONDS)
                var nFrames = (nSec * fps).toInt()
                val step = if (nFrames > MAX_FRAMES) (nFrames + MAX_FRAMES - 1) / MAX_FRAMES else 1
                if (step > 1) nFrames = (nFrames + step - 1) / step

                val sums = mutableMapOf<String, Long>()
                val counts = mutableMapOf<String, Int>()

                // ---- phase 1: seg once per second -> per-second prob masks ----
                val probWork = ArrayList<FloatArray>() // [nSec] workH*workW, prob in working frame
                val probDisp = ArrayList<FloatArray>() // [nSec] dispH*dispW, for the overlay
                for (k in 0 until nSec) {
                    var t = System.nanoTime()
                    val frame = retriever.getFrameAtTime(k * 1_000_000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    acc("sample seg frame (1/s)", sums, counts, t)
                    if (frame == null) {
                        probWork.add(FloatArray(workH * workW))
                        probDisp.add(FloatArray(dispH * dispW))
                        continue
                    }
                    val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                    val bgr = bitmapToBgr(work)
                    t = System.nanoTime()
                    val (sq, yOff, xOff, side) = padToSquare(bgr)
                    acc("pad-to-square", sums, counts, t)
                    t = System.nanoTime()
                    val segInput = bgrToOnnxTensor(sq, segSize)
                    acc("seg prep (resize+normalize)", sums, counts, t)
                    t = System.nanoTime()
                    val logits = runOnnx(segSession, segInput)
                    acc("seg ONNX run", sums, counts, t)
                    val prob = FloatArray(segSize * segSize) { i -> sigmoid(logits[i]) }
                    t = System.nanoTime()
                    val probMat = Mat(segSize, segSize, CvType.CV_32FC1)
                    probMat.put(0, 0, prob)
                    val full = Mat()
                    Imgproc.resize(probMat, full, Size(side.toDouble(), side.toDouble()))
                    val frameProb = full.submat(Rect(xOff, yOff, workW, workH))
                    val pf = FloatArray(workH * workW)
                    frameProb.get(0, 0, pf)
                    probWork.add(pf)
                    val dpMat = Mat()
                    Imgproc.resize(frameProb, dpMat, Size(dispW.toDouble(), dispH.toDouble()))
                    val dp = FloatArray(dispH * dispW)
                    dpMat.get(0, 0, dp)
                    probDisp.add(dp)
                    acc("seg postproc->masks", sums, counts, t)
                    runOnUiThread { txtResult.text = getString(R.string.processing_video, k + 1, nSec) }
                }

                // ---- phase 2: every original frame -> interpolated crop + cls ----
                val origDisp = ArrayList<Bitmap>() // display-res original frames
                val crops = ArrayList<Bitmap>()    // CROP_DISP x CROP_DISP crops
                val clsProbs = ArrayList<Float>()
                val infoIdx = ArrayList<Int>()      // indices of informative frames (cls >= 0.5)
                for (i in 0 until nFrames) {
                    val tSec = i * step / fps
                    var t = System.nanoTime()
                    val frame = retriever.getFrameAtTime((tSec * 1_000_000).toLong(), MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    acc("extract frame", sums, counts, t)
                    if (frame == null) continue
                    origDisp.add(Bitmap.createScaledBitmap(frame, dispW, dispH, true))
                    val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                    val bgr = bitmapToBgr(work)

                    t = System.nanoTime()
                    val k = tSec.toInt().coerceAtMost(nSec - 1)
                    val k1 = (k + 1).coerceAtMost(nSec - 1)
                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                    val p0 = probWork[k]; val p1 = probWork[k1]
                    var x1 = Int.MAX_VALUE; var x2 = 0; var y1 = Int.MAX_VALUE; var y2 = 0; var any = false
                    var idx = 0
                    for (yy in 0 until workH) {
                        for (xx in 0 until workW) {
                            if (((1 - a) * p0[idx] + a * p1[idx]) > 0.5f) {
                                any = true
                                if (xx < x1) x1 = xx; if (xx > x2) x2 = xx
                                if (yy < y1) y1 = yy; if (yy > y2) y2 = yy
                            }
                            idx++
                        }
                    }
                    acc("mask interp + bbox", sums, counts, t)

                    t = System.nanoTime()
                    var cropBgr = Mat.zeros(clsSize, clsSize, CvType.CV_8UC3)
                    if (any) {
                        val x2e = x2 + 1; val y2e = y2 + 1
                        cropBgr = cropAndPad(bgr, (x1 + x2e) / 2.0, (y1 + y2e) / 2.0, max(x2e - x1, y2e - y1))
                    }
                    crops.add(Bitmap.createScaledBitmap(bgrToBitmap(cropBgr), CROP_DISP, CROP_DISP, true))
                    acc("crop per frame", sums, counts, t)

                    t = System.nanoTime()
                    val clsInput = clsPrepTensor(cropBgr)
                    acc("cls prep (resize+CLAHE)", sums, counts, t)
                    t = System.nanoTime()
                    val clsLogits = runOnnx(clsSession, clsInput)
                    acc("cls ONNX run", sums, counts, t)
                    val p = sigmoid(clsLogits[0])
                    clsProbs.add(p)
                    if (p >= 0.5f) infoIdx.add(origDisp.size - 1)
                    if (i % 30 == 0) runOnUiThread { txtResult.text = getString(R.string.processing_video, i + 1, nFrames) }
                }
                retriever.release()
                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                val meanCls = if (clsProbs.isNotEmpty()) clsProbs.average() else 0.0
                val summary = sums.entries.joinToString("\n") { (lbl, s) ->
                    "$lbl:  mean ${s / counts[lbl]!!} ms  (n=${counts[lbl]})"
                } + "\nfps=$fps  frames=$nFrames  seconds=$nSec" +
                    "\ncls prob:  mean %.3f  min %.3f  max %.3f  | informative frames: %d/%d (%.0f%%)".format(
                        meanCls, clsProbs.minOrNull() ?: 0f, clsProbs.maxOrNull() ?: 0f,
                        infoIdx.size, clsProbs.size, 100.0 * infoIdx.size / clsProbs.size.coerceAtLeast(1)) +
                    "\nprocessing total:  $wallMs ms"
                playVideo(origDisp, probDisp, crops, infoIdx, fps, summary)
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.message}"
                }
            }
        }.start()
    }

    /** Play all three videos at the original fps; mask overlay morphs between per-second masks. */
    private fun playVideo(origDisp: List<Bitmap>, probDisp: List<FloatArray>, crops: List<Bitmap>,
                          infoIdx: List<Int>, fps: Float, summary: String) {
        if (origDisp.isEmpty()) return
        val nFrames = origDisp.size
        val nSec = probDisp.size
        val dispW = origDisp[0].width
        val dispH = origDisp[0].height
        val overlayBitmap = Bitmap.createBitmap(dispW, dispH, Bitmap.Config.ARGB_8888)
        val outPx = IntArray(dispW * dispH)
        val green = ContextCompat.getColor(this, R.color.mask_green)
        val gr = (green shr 16) and 0xFF; val gg = (green shr 8) and 0xFF; val gb = green and 0xFF
        runOnUiThread {
            setBusy(true)
            txtResult.setText(R.string.playing_video)
            txtTimings.text = summary
            val handler = Handler(Looper.getMainLooper())
            var tick = 0
            var infoPtr = 0
            val runnable = object : Runnable {
                override fun run() {
                    val i = tick
                    val tSec = i.toDouble() / fps
                    val k = tSec.toInt().coerceAtMost(nSec - 1)
                    val k1 = (k + 1).coerceAtMost(nSec - 1)
                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                    val p0 = probDisp[k]; val p1 = probDisp[k1]
                    origDisp[i].getPixels(outPx, 0, dispW, 0, 0, dispW, dispH)
                    for (j in outPx.indices) {
                        val m = ((1 - a) * p0[j] + a * p1[j]).coerceIn(0f, 1f)
                        if (m > 0.5f) {
                            val alpha = 0.55f
                            val p = outPx[j]
                            val r = ((1 - alpha) * ((p shr 16) and 0xFF) + alpha * gr).toInt()
                            val g = ((1 - alpha) * ((p shr 8) and 0xFF) + alpha * gg).toInt()
                            val b = ((1 - alpha) * (p and 0xFF) + alpha * gb).toInt()
                            outPx[j] = 0xFF000000.toInt() or (r shl 16) or (g shl 8) or b
                        }
                    }
                    overlayBitmap.setPixels(outPx, 0, dispW, 0, 0, dispW, dispH)
                    imgVideoOrig.setImageBitmap(overlayBitmap)
                    imgVideoCrop.setImageBitmap(crops[i])
                    while (infoPtr < infoIdx.size && infoIdx[infoPtr] <= i) infoPtr++
                    if (infoPtr > 0) imgVideoInfo.setImageBitmap(crops[infoIdx[infoPtr - 1]])
                    tick++
                    if (tick < nFrames) handler.postDelayed(this, (1000L / fps).toLong())
                    else {
                        setBusy(false)
                        // inside this anonymous Runnable, `this` is the Runnable -> qualify the Activity
                        txtResult.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.teal_700))
                        txtResult.setText(R.string.ready)
                    }
                }
            }
            handler.post(runnable)
        }
    }

    // ---- seg/cls inference -------------------------------------------------

    private fun runOnnx(session: OrtSession, input: OnnxTensor): FloatArray {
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
    private fun bgrToOnnxTensor(bgr: Mat, size: Int): OnnxTensor {
        val resized = Mat()
        Imgproc.resize(bgr, resized, Size(size.toDouble(), size.toDouble()))
        val rgb = Mat()
        Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_BGR2RGB)
        return rgbToOnnxTensor(rgb)
    }

    /** RGB float pipeline: /255 -> (x-mean)/std -> NCHW. Mirrors seg_val/cls_val normalize. */
    private fun rgbToOnnxTensor(rgb: Mat): OnnxTensor {
        val f = Mat()
        rgb.convertTo(f, CvType.CV_32FC3, 1.0 / 255.0)
        Core.subtract(f, Scalar(0.485, 0.456, 0.406), f)
        Core.divide(f, Scalar(0.229, 0.224, 0.225), f)
        val n = f.rows() * f.cols()
        val hwc = FloatArray(n * 3)
        f.get(0, 0, hwc)
        val chw = FloatArray(n * 3) // HWC -> CHW
        for (c in 0..2) for (i in 0 until n) chw[c * n + i] = hwc[i * 3 + c]
        return OnnxTensor.createTensor(
            ortEnv, FloatBuffer.wrap(chw),
            longArrayOf(1, 3, f.rows().toLong(), f.cols().toLong())
        )
    }

    /** cls_val_transforms preprocessing: resize 256, CLAHE on LAB-L (clip 2.0, tile 8x8,
     *  black stays black), ImageNet normalize -> NCHW OnnxTensor. Caller runs the model. */
    private fun clsPrepTensor(cropBgr: Mat): OnnxTensor {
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
        Core.compare(maxc, Scalar(0.0), valid, Core.CMP_GT) // 255 where any channel > 0
        val invalid = Mat()
        Core.bitwise_not(valid, invalid)

        val lab = Mat()
        // OpenCV 4.x Java bindings use COLOR_RGB2Lab / COLOR_Lab2RGB (values 45 / 57);
        // the old ALL-CAPS names only exist in the Python bindings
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

    // ---- post-processing (mirrors crop_inf.py / eval_cc.py / crop_frames.py) --

    private data class Padded(val sq: Mat, val yOff: Int, val xOff: Int, val side: Int)

    /** pad_to_square_info: black square canvas, frame centered. */
    private fun padToSquare(bgr: Mat): Padded {
        val h = bgr.rows(); val w = bgr.cols()
        val side = max(h, w)
        val sq = Mat.zeros(side, side, CvType.CV_8UC3)
        val yOff = (side - h) / 2; val xOff = (side - w) / 2
        bgr.copyTo(sq.submat(Rect(xOff, yOff, w, h)))
        return Padded(sq, yOff, xOff, side)
    }

    /** largest_cc_mask: keep only the largest connected component (4-connectivity). */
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

    /** fit_ellipse_on_cc: rendered filled ellipse on the largest CC's contour (fallback: CC). */
    private fun fitEllipseOnCc(bin01: Mat): Mat {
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
        if (contour.total() < 5) return cc // cv2.fitEllipse needs >= 5 points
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

    /** crop_and_pad: square crop of [size] around (cx, cy), black padding outside the frame. */
    private fun cropAndPad(src: Mat, cx: Double, cy: Double, size: Int): Mat {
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

    // ---- small helpers -------------------------------------------------------

    private fun bitmapToBgr(b: Bitmap): Mat {
        val rgba = Mat()
        Utils.bitmapToMat(b, rgba)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        return bgr
    }

    private fun bgrToBitmap(m: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(m, rgba, Imgproc.COLOR_BGR2RGBA)
        val b = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, b)
        return b
    }

    /** "x.onnx" -> "x_int8.onnx" if that quantized variant exists in assets, else "x.onnx". */
    private fun modelAsset(base: String): String {
        val q = base.replace(".onnx", "_int8.onnx")
        return if (assets.list("")?.contains(q) == true) q else base
    }

    private fun assetFilePath(name: String): String {
        val f = File(filesDir, name)
        if (!f.exists()) {
            assets.open(name).use { input -> FileOutputStream(f).use { out -> input.copyTo(out) } }
        }
        return f.absolutePath
    }

    private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

    /** Input spatial size S of a [1,3,S,S] ONNX input named "input". */
    private fun inputSizeOf(session: OrtSession): Int {
        val info = session.inputInfo["input"]!!.info
        val shape = (info as ai.onnxruntime.TensorInfo).shape
        return shape[2].toInt()
    }

    private companion object {
        const val MAX_VIDEO_SECONDS = 30 // only the first 30 s of a video are processed
        const val MAX_FRAMES = 1200      // safety cap on frame count (memory)
        const val DISP_W = 144           // display width for the three playback videos
        const val CROP_DISP = 128        // stored crop size per frame
    }
}

package com.example.drretina

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ArrayAdapter
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.core.content.ContextCompat
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import kotlin.math.roundToInt

/**
 * Single-video page (whole video; seg runs at 5 fps on every segStep-th frame, crop+cls
 * at 15 fps on every step-th frame with the seg mask interpolated 5->15 fps; playback in
 * real time at the original fps by holding each processed frame for step ticks):
 *   top card    : original video + interpolated seg mask overlay (original fps)
 *   middle card : LENS-cropped video (ellipse lens crop per processed frame)
 *   bottom card : informative-only clip (lens crops with cls prob >= 0.5)
 *
 * Frames come from one SequentialVideoDecoder pass (MediaExtractor + MediaCodec,
 * hardware decoder, buffer-mode output). Only frames needed by seg or cls are converted
 * to Bitmaps; frames used by both stages are converted once and share the same BGR mat.
 *
 * Orientation: MediaCodec decodes in coded orientation, so the KEY_ROTATION metadata is
 * read from MediaMetadataRetriever and re-applied per frame (orient), same appearance as
 * the first, retriever-based version. The original video keeps its native aspect; only
 * the model input frame is center-cropped square.
 *
 * Seg runs every segStep-th frame. A cls frame between two seg frames waits in a short
 * queue until the next mask is available, then uses the same interpolation as the former
 * two-pass implementation: m(t) = (1-a)*p_k + a*p_{k+1}. Work-res masks are stored at
 * half resolution to bound memory on long videos.
 *
 * The processed result is kept and can be replayed any number of times (Replay button).
 */
class VideoActivity : AppCompatActivity() {

    private lateinit var pipeline: Pipeline

    private lateinit var btnPickVideo: Button
    private lateinit var btnReplay: Button
    private lateinit var progress: ProgressBar
    private lateinit var txtResult: TextView
    private lateinit var txtTimings: TextView
    private lateinit var imgVideoOrig: ImageView
    private lateinit var imgVideoCrop: ImageView
    private lateinit var imgVideoInfo: ImageView
    private lateinit var spinSegFps: Spinner
    private lateinit var spinClsFps: Spinner

    private val handler = Handler(Looper.getMainLooper())
    private var playRunnable: Runnable? = null
    private var playing = false
    private var lastResult: VideoResult? = null

    /** Everything needed to replay the processed video without re-running the models.
     *  Frames are stored as JPEG bytes (not Bitmaps): at 512x512 a Bitmap is ~1 MB each,
     *  which would not fit the heap for a whole video. */
    private data class VideoResult(
        val origDisp: List<ByteArray>,   // JPEG original frames at (origW x origH), rotated, native aspect
        val origW: Int,
        val origH: Int,
        val probDisp: List<FloatArray>,  // per-seg-frame prob masks at (origW x origH) for the overlay
        val lensCrops: List<ByteArray>,  // JPEG CROP_DISP x CROP_DISP lens crop per processed frame
        val infoIdx: List<Int>,          // indices of informative frames (cls >= 0.5)
        val fps: Float,
        val step: Int,                   // cls every step-th frame; playback holds each
                                         // processed frame for step ticks (real-time speed)
        val segStep: Int,                // seg every segStep-th frame; overlay morphs per segStep
        val summary: String
    )

    private data class PendingFrame(
        val index: Long,
        val origJpeg: ByteArray,
        val bgrWork: Mat,
    )

    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) processVideo(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_video)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        btnPickVideo = findViewById(R.id.btnPickVideo)
        btnReplay = findViewById(R.id.btnReplay)
        progress = findViewById(R.id.progressRunning)
        txtResult = findViewById(R.id.txtResult)
        txtTimings = findViewById(R.id.txtTimings)
        imgVideoOrig = findViewById(R.id.imgVideoOrig)
        imgVideoCrop = findViewById(R.id.imgVideoCrop)
        imgVideoInfo = findViewById(R.id.imgVideoInfo)
        spinSegFps = findViewById(R.id.spinSegFps)
        spinClsFps = findViewById(R.id.spinClsFps)
        val fpsAdapter = ArrayAdapter.createFromResource(
            this, R.array.fps_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinSegFps.adapter = fpsAdapter
        spinClsFps.adapter = fpsAdapter
        spinSegFps.setSelection(DEFAULT_SEG_FPS_INDEX) // "5"
        spinClsFps.setSelection(DEFAULT_CLS_FPS_INDEX) // "15"

        btnPickVideo.setOnClickListener { pickVideo.launch("video/*") }
        btnReplay.isEnabled = false
        btnReplay.setOnClickListener {
            val r = lastResult
            if (r != null && !playing) playVideo(r)
        }

        try {
            pipeline = Pipeline(this)
            pipeline.loadModels()
            pipeline.forceInputSize(MODEL_INPUT)
            txtResult.setText(R.string.ready)
            txtTimings.text = "models: ${pipeline.loadedModelNames()}"
        } catch (e: Exception) {
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = "Startup error: ${e.javaClass.simpleName}: ${e.message}\n" +
                "assets present: ${assets.list("")?.joinToString() ?: "<none>"}"
        }
    }

    override fun onDestroy() {
        playRunnable?.let { handler.removeCallbacks(it) }
        if (::pipeline.isInitialized) pipeline.close()
        AppLog.close()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- video processing

    private fun acc(label: String, sums: MutableMap<String, Double>, counts: MutableMap<String, Int>, t0nano: Long) {
        sums[label] = (sums[label] ?: 0.0) + (System.nanoTime() - t0nano) / 1_000_000.0
        counts[label] = (counts[label] ?: 0) + 1
    }

    /** Rotate by the video's KEY_ROTATION (MediaCodec decodes in coded orientation; the
     *  retriever used to apply this for us in the first version). Keeps native aspect. */
    private fun orient(bmp: Bitmap, rotation: Int): Bitmap {
        if (rotation == 0) return bmp
        val m = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    /** Center-crop to a square -- applied to the MODEL input frame only, not to the
     *  displayed original video. */
    private fun squareCrop(bmp: Bitmap): Bitmap {
        val side = minOf(bmp.width, bmp.height)
        return Bitmap.createBitmap(bmp, (bmp.width - side) / 2, (bmp.height - side) / 2, side, side)
    }

    private fun processVideo(uri: Uri) {
        val segFpsSel = (spinSegFps.selectedItem as String).toFloat().coerceAtLeast(1f)
        val clsFpsSel = (spinClsFps.selectedItem as String).toFloat().coerceAtLeast(1f)
        runOnUiThread {
            setBusy(true)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
            txtResult.setText(R.string.running)
            txtTimings.text = ""
        }
        Thread {
            val wall0 = System.nanoTime()
            fun elapsedS() = (System.nanoTime() - wall0) / 1_000_000_000
            val logPath = AppLog.start(this, "video")
            AppLog.log("uri=$uri")
            runOnUiThread { txtTimings.text = getString(R.string.log_writing, logPath) }
            try {
                // Metadata only (duration/fps) -- cheap, decodes nothing.
                val meta = MediaMetadataRetriever()
                meta.setDataSource(this, uri)
                val durMs = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                val fps = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                    ?.toFloatOrNull()?.takeIf { it > 0f } ?: 30f
                // MediaCodec decodes in CODED orientation; the retriever applies the rotation
                // metadata. Re-apply it ourselves (the first, retriever-based version got
                // rotated frames for free from getFrameAtTime).
                val rotation = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                meta.release()
                AppLog.log("metadata: durationMs=$durMs fps=$fps rotation=$rotation segFps=$segFpsSel clsFps=$clsFpsSel")
                val vinfo = SequentialVideoDecoder.probe(this, uri)
                AppLog.log("track: mime=${vinfo.mime} ${vinfo.width}x${vinfo.height} durationUs=${vinfo.durationUs}")
                val fw = vinfo.width    // coded frame dims (e.g. 1920x1080 landscape)
                val fh = vinfo.height
                val decodeW = fw / 2    // decoder output size (coded orientation)
                val decodeH = fh / 2
                // after rotation + center square crop the working frame is square
                val workSide = minOf(fw, fh) / 2
                val workW = workSide
                val workH = workSide
                val halfW = workSide / 2
                val halfH = workSide / 2 // masks stored at half res (memory bound)
                // original video: rotated, native aspect, scaled to ORIG_DISP_W px width
                val rotW = if (rotation % 180 != 0) fh else fw
                val rotH = if (rotation % 180 != 0) fw else fh
                val origDispW = ORIG_DISP_W
                val origDispH = (rotH * ORIG_DISP_W.toDouble() / rotW).roundToInt().coerceAtLeast(1)
                val durationUs = vinfo.durationUs.takeIf { it > 0L } ?: (durMs * 1000L)
                val nTotal = (durationUs / 1_000_000.0 * fps).roundToInt().coerceAtLeast(1)
                // cls at the chosen cls fps (capped at MAX_FRAMES frames); seg at the chosen seg fps
                val capStep = (nTotal + MAX_FRAMES - 1) / MAX_FRAMES
                val step = maxOf(
                    (fps / clsFpsSel).roundToInt().coerceAtLeast(1),
                    capStep
                )
                val segStep = maxOf(
                    (fps / segFpsSel).roundToInt().coerceAtLeast(1),
                    capStep,
                    1
                )
                val nFrames = (nTotal + step - 1) / step       // cls frames
                val nSeg = (nTotal + segStep - 1) / segStep     // seg masks
                AppLog.log("params: decode=${decodeW}x${decodeH} work=${workW}x${workH} origDisp=${origDispW}x${origDispH} " +
                    "model=${MODEL_INPUT}px nTotal=$nTotal segStep=$segStep (~${fps / segStep}fps, nSeg=$nSeg) " +
                    "step=$step (~${fps / step}fps, nFrames=$nFrames)")

                val sums = mutableMapOf<String, Double>()
                val counts = mutableMapOf<String, Int>()
                var frameErrors = 0

                val probHalf = Array<FloatArray?>(nSeg) { null }
                val probDisp = Array<FloatArray?>(nSeg) { null }
                val origDisp = ArrayList<ByteArray>()
                val lensCrops = ArrayList<ByteArray>()
                val clsProbs = ArrayList<Float>()
                val infoIdx = ArrayList<Int>()
                val pending = ArrayDeque<PendingFrame>()

                fun processCls(frame: PendingFrame) {
                    try {
                        val idx = frame.index
                        val tSec = idx / fps
                        var t = System.nanoTime()
                        val k = (idx / segStep).toInt().coerceAtMost(nSeg - 1)
                        val k1 = (k + 1).coerceAtMost(nSeg - 1)
                        val a = ((idx - k.toLong() * segStep).toFloat() / segStep).coerceIn(0f, 1f)
                        val p0 = probHalf[k]!!
                        val p1 = if (a == 0f) p0 else probHalf[k1]!!
                        val interp = FloatArray(halfH * halfW)
                        for (j in interp.indices) interp[j] = (1 - a) * p0[j] + a * p1[j]
                        acc("mask interp 5->15fps", sums, counts, t)

                        t = System.nanoTime()
                        val halfMat = Mat(halfH, halfW, CvType.CV_32FC1)
                        val probMat = Mat()
                        try {
                            halfMat.put(0, 0, interp)
                            Imgproc.resize(
                                halfMat, probMat, Size(workW.toDouble(), workH.toDouble())
                            )
                        } finally {
                            halfMat.release()
                        }
                        val mask = try {
                            pipeline.ellipseMaskFromProb(probMat)
                        } finally {
                            probMat.release()
                        }
                        acc("lens fit (CC+ellipse) per frame", sums, counts, t)

                        t = System.nanoTime()
                        try {
                            val hasLens = Core.countNonZero(mask) > 0
                            val cropBgr = pipeline.cropFromMask(frame.bgrWork, mask)
                            try {
                                val cropBitmap = pipeline.bgrToBitmap(cropBgr)
                                val scaledCrop = Bitmap.createScaledBitmap(
                                    cropBitmap, CROP_DISP, CROP_DISP, true
                                )
                                val lensJpeg = try {
                                    jpeg(scaledCrop)
                                } finally {
                                    if (scaledCrop !== cropBitmap) scaledCrop.recycle()
                                    cropBitmap.recycle()
                                }
                                acc("lens crop per frame", sums, counts, t)

                                t = System.nanoTime()
                                val p = if (hasLens) {
                                    val q = pipeline.clsProb(cropBgr)
                                    acc("cls @${pipeline.clsSize} (CLAHE+ONNX) per frame", sums, counts, t)
                                    q
                                } else 0f
                                val outputIndex = origDisp.size
                                origDisp.add(frame.origJpeg)
                                lensCrops.add(lensJpeg)
                                clsProbs.add(p)
                                if (p >= 0.5f) infoIdx.add(outputIndex)
                                AppLog.log(
                                    "frame idx=$idx tSec=$tSec cls=$p lens=$hasLens elapsed=${elapsedS()}s"
                                )
                                runOnUiThread {
                                    txtResult.text = getString(
                                        R.string.processing_cls,
                                        clsProbs.size, nFrames, 100 * clsProbs.size / nFrames, elapsedS()
                                    )
                                }
                            } finally {
                                cropBgr.release()
                            }
                        } finally {
                            mask.release()
                        }
                    } catch (e: Throwable) {
                        frameErrors++
                        AppLog.error("cls frame idx=${frame.index} failed", e)
                    }
                }

                fun drainPending() {
                    while (pending.isNotEmpty()) {
                        val frame = pending.removeFirst()
                        try {
                            processCls(frame)
                        } finally {
                            frame.bgrWork.release()
                        }
                    }
                }

                val decodeResult: SequentialVideoDecoder.DecodeResult
                try {
                    decodeResult = SequentialVideoDecoder(this, uri).decode(
                        decodeW,
                        decodeH,
                        frameFilter = { _, idx -> idx % segStep == 0L || idx % step == 0L },
                    ) { raw, ptsUs, idx ->
                        val isSeg = idx % segStep == 0L
                        val isCls = idx % step == 0L
                        var rotated: Bitmap? = null
                        var square: Bitmap? = null
                        var work: Mat? = null
                        var workTransferred = false
                        try {
                            rotated = orient(raw, rotation)
                            square = squareCrop(rotated)
                            work = pipeline.bitmapToBgr(square)

                            if (isSeg) {
                                val k = (idx / segStep).toInt().coerceAtMost(nSeg - 1)
                                try {
                                    var t = System.nanoTime()
                                    val frameProb = pipeline.segProbMat(work)
                                    acc("seg @${pipeline.segSize} (pad+ONNX+resize)", sums, counts, t)
                                    t = System.nanoTime()
                                    try {
                                        val sideDisp = minOf(origDispW, origDispH)
                                        val sqMat = Mat()
                                        val dpMat = Mat.zeros(origDispH, origDispW, CvType.CV_32FC1)
                                        val halfMat = Mat()
                                        try {
                                            Imgproc.resize(
                                                frameProb, sqMat,
                                                Size(sideDisp.toDouble(), sideDisp.toDouble())
                                            )
                                            val dpRoi = dpMat.submat(
                                                (origDispH - sideDisp) / 2,
                                                (origDispH + sideDisp) / 2,
                                                (origDispW - sideDisp) / 2,
                                                (origDispW + sideDisp) / 2
                                            )
                                            try {
                                                sqMat.copyTo(dpRoi)
                                            } finally {
                                                dpRoi.release()
                                            }
                                            val dp = FloatArray(origDispH * origDispW)
                                            dpMat.get(0, 0, dp)
                                            Imgproc.resize(
                                                frameProb, halfMat,
                                                Size(halfW.toDouble(), halfH.toDouble())
                                            )
                                            val pf = FloatArray(halfH * halfW)
                                            halfMat.get(0, 0, pf)
                                            probDisp[k] = dp
                                            probHalf[k] = pf
                                        } finally {
                                            sqMat.release()
                                            dpMat.release()
                                            halfMat.release()
                                        }
                                    } finally {
                                        frameProb.release()
                                    }
                                    acc("seg postproc->masks", sums, counts, t)
                                    AppLog.log("seg k=$k idx=$idx done, elapsed=${elapsedS()}s")
                                } catch (e: Throwable) {
                                    frameErrors++
                                    AppLog.error("seg frame idx=$idx failed", e)
                                }
                                if (probHalf[k] == null) {
                                    probHalf[k] = FloatArray(halfH * halfW)
                                    probDisp[k] = FloatArray(origDispH * origDispW)
                                }
                                drainPending()
                                runOnUiThread {
                                    txtResult.text = getString(
                                        R.string.processing_seg,
                                        k + 1, nSeg, 100 * (k + 1) / nSeg, elapsedS()
                                    )
                                }
                            }

                            if (isCls) {
                                val scaledOrig = Bitmap.createScaledBitmap(
                                    rotated, origDispW, origDispH, true
                                )
                                val origJpeg = try {
                                    jpeg(scaledOrig)
                                } finally {
                                    if (scaledOrig !== rotated) scaledOrig.recycle()
                                }
                                val frame = PendingFrame(idx, origJpeg, work)
                                if (isSeg) {
                                    processCls(frame)
                                } else {
                                    pending.addLast(frame)
                                    workTransferred = true
                                }
                            }
                        } catch (e: Throwable) {
                            frameErrors++
                            AppLog.error("frame idx=$idx ptsUs=$ptsUs failed", e)
                        } finally {
                            if (!workTransferred) work?.release()
                            if (square != null && square !== rotated) square.recycle()
                            if (rotated != null && rotated !== raw) rotated.recycle()
                        }
                    }

                    for (k in 0 until nSeg) {
                        if (probHalf[k] == null) {
                            probHalf[k] = FloatArray(halfH * halfW)
                            probDisp[k] = FloatArray(origDispH * origDispW)
                        }
                    }
                    drainPending()
                } finally {
                    pending.forEach { it.bgrWork.release() }
                }
                AppLog.log(
                    "single pass done: decodedFrames=${decodeResult.decodedFrames} " +
                        "convertedFrames=${decodeResult.convertedFrames} " +
                        "decodeMs=${decodeResult.decodeMs} conversionMs=${decodeResult.conversionMs} " +
                        "processed=${clsProbs.size} frameErrors=$frameErrors"
                )
                sums["decode (MediaCodec sequential)"] = decodeResult.decodeMs.toDouble()
                counts["decode (MediaCodec sequential)"] =
                    decodeResult.decodedFrames.toInt().coerceAtLeast(1)
                sums["YUV->RGBA + scale"] = decodeResult.conversionMs.toDouble()
                counts["YUV->RGBA + scale"] =
                    decodeResult.convertedFrames.toInt().coerceAtLeast(1)

                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                val meanCls = if (clsProbs.isNotEmpty()) clsProbs.average() else 0.0
                val summary = sums.entries.joinToString("\n") { (lbl, s) ->
                    val n = counts[lbl]!!
                    "$lbl:  mean %.2f ms  (n=$n)".format(s / n)
                } + "\nfps=$fps  decoded=${decodeResult.decodedFrames}  converted=${decodeResult.convertedFrames}  " +
                    "cls: ${clsProbs.size}/$nTotal (step=$step, ~${fps / step}fps)  " +
                    "seg: $nSeg masks (segStep=$segStep, ~${fps / segStep}fps)  frameErrors=$frameErrors" +
                    "\ncls prob:  mean %.3f  min %.3f  max %.3f  | informative frames: %d/%d (%.0f%%)".format(
                        meanCls, clsProbs.minOrNull() ?: 0f, clsProbs.maxOrNull() ?: 0f,
                        infoIdx.size, clsProbs.size, 100.0 * infoIdx.size / clsProbs.size.coerceAtLeast(1)) +
                    "\nprocessing total:  $wallMs ms" +
                    "\nlog: $logPath"
                AppLog.log("summary: " + summary.replace("\n", " | "))
                val result = VideoResult(origDisp, origDispW, origDispH, probDisp.map { it!! }, lensCrops, infoIdx, fps, step, segStep, summary)
                lastResult = result
                playVideo(result)
            } catch (e: Throwable) {
                // Throwable (not just Exception): an Error in this thread would otherwise
                // kill the whole process silently (app "returns to home screen")
                AppLog.error("processVideo failed after ${elapsedS()}s", e)
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.javaClass.simpleName}: ${e.message}"
                }
            }
        }.start()
    }

    // ---------------------------------------------------------------- playback (replayable)

    /** Play the three videos in REAL TIME at the original fps: each processed frame is held
     *  for `step` ticks, and the mask overlay morphs every tick between the per-frame masks. */
    private fun jpeg(bmp: Bitmap): ByteArray {
        ByteArrayOutputStream().use { bos ->
            if (!bmp.compress(Bitmap.CompressFormat.JPEG, 90, bos)) {
                throw IllegalStateException("JPEG compression failed")
            }
            return bos.toByteArray()
        }
    }

    private fun decodeJpeg(b: ByteArray): Bitmap =
        BitmapFactory.decodeByteArray(b, 0, b.size)

    private fun playVideo(res: VideoResult) {
        val origDisp = res.origDisp
        if (origDisp.isEmpty()) return
        val nFrames = origDisp.size
        val step = res.step
        val nTicks = nFrames * step
        val probDisp = res.probDisp
        val nMasks = probDisp.size
        val fps = res.fps
        val segStep = res.segStep
        val dispW = res.origW
        val dispH = res.origH
        val overlayBitmap = Bitmap.createBitmap(dispW, dispH, Bitmap.Config.ARGB_8888)
        val outPx = IntArray(dispW * dispH)
        val green = ContextCompat.getColor(this, R.color.mask_green)
        val gr = (green shr 16) and 0xFF; val gg = (green shr 8) and 0xFF; val gb = green and 0xFF
        playing = true
        runOnUiThread {
            setBusy(true)
            txtResult.setText(R.string.playing_video)
            txtTimings.text = res.summary
            var tick = 0
            var infoPtr = 0
            var curI = -1
            var curOrig: Bitmap? = null
            var curCrop: Bitmap? = null
            var curInfoI = -1
            var curInfo: Bitmap? = null
            val runnable = object : Runnable {
                override fun run() {
                    val i = (tick / step).coerceAtMost(nFrames - 1) // held frame
                    // overlay mask morphs between the 5 fps seg masks around this tick
                    val k = (tick / segStep).coerceAtMost(nMasks - 1)
                    val k1 = (k + 1).coerceAtMost(nMasks - 1)
                    val a = ((tick - k * segStep).toFloat() / segStep).coerceIn(0f, 1f)
                    val p0 = probDisp[k]; val p1 = probDisp[k1]
                    if (i != curI) { // decode the held frame's JPEGs once per held frame
                        curOrig?.recycle(); curCrop?.recycle()
                        curOrig = decodeJpeg(origDisp[i])
                        curCrop = decodeJpeg(res.lensCrops[i])
                        curI = i
                    }
                    curOrig!!.getPixels(outPx, 0, dispW, 0, 0, dispW, dispH)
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
                    imgVideoCrop.setImageBitmap(curCrop)
                    while (infoPtr < res.infoIdx.size && res.infoIdx[infoPtr] <= i) infoPtr++
                    if (infoPtr > 0) {
                        val ii = res.infoIdx[infoPtr - 1]
                        if (ii != curInfoI) {
                            curInfo?.recycle()
                            curInfo = decodeJpeg(res.lensCrops[ii])
                            curInfoI = ii
                        }
                        imgVideoInfo.setImageBitmap(curInfo)
                    }
                    tick++
                    if (tick < nTicks) handler.postDelayed(this, (1000L / fps).toLong().coerceAtLeast(1L))
                    else {
                        playing = false
                        playRunnable = null
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this@VideoActivity, R.color.teal_700))
                        txtResult.setText(R.string.replay_hint)
                    }
                }
            }
            playRunnable = runnable
            handler.post(runnable)
        }
    }

    private fun setBusy(busy: Boolean) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnPickVideo.isEnabled = !busy
        btnReplay.isEnabled = !busy && lastResult != null
    }

    private companion object {
        const val MODEL_INPUT = 128      // seg + cls ONNX input resolution (models are size-agnostic)
        const val MAX_FRAMES = 900       // safety cap on cls frame count (frames stored as JPEG)
        const val CROP_DISP = 128        // seg/cls output (lens crop + informative clip): 128x128
        const val ORIG_DISP_W = 128      // displayed videos are scaled to 128 px width (native
                                         // aspect for the original); keeps the per-tick overlay
                                         // loop fast and the stored masks/JPEGs small (no OOM)
        // indices into R.array.fps_options: "5" and "15"
        const val DEFAULT_SEG_FPS_INDEX = 3
        const val DEFAULT_CLS_FPS_INDEX = 5
    }
}

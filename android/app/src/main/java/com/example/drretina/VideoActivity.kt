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
import android.widget.AdapterView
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
import java.io.File
import java.io.FileOutputStream
import kotlin.math.roundToInt

/**
 * Single-video page (whole video; seg runs at 5 fps on every segStep-th frame, crop+cls
 * at 15 fps on every step-th frame with the seg mask interpolated 5->15 fps; playback in
 * real time at the original fps by holding each processed frame for step ticks):
 *   top card    : original video + interpolated seg mask overlay (original fps)
 *   middle card : LENS-cropped video (ellipse lens crop per processed frame)
 *   bottom card : informative-only clip (lens crops with cls prob >= selected threshold)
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
 * The processed annotations and compressed frames are cached for this activity. Threshold and
 * playback-resolution changes rebuild playback without seg, cls, or another video decode; the
 * processing-fps controls are locked until another video is picked.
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
    private lateinit var spinPlaybackRes: Spinner
    private lateinit var spinThreshold: Spinner

    private val handler = Handler(Looper.getMainLooper())
    private var playRunnable: Runnable? = null
    private var playing = false
    private var lastResult: VideoResult? = null
    private var overlayRenderer: OverlayRenderer? = null

    @Volatile
    private var annotationDir: File? = null

    /** Everything needed to replay without model inference or another video decode.
     *  Compressed frames live in the app cache; masks and probabilities remain in memory. */
    private data class VideoResult(
        val origDisp: List<File>,
        val origW: Int,
        val origH: Int,
        val probDisp: List<FloatArray>,
        val probW: Int,
        val probH: Int,
        val lensCrops: List<File>,
        val clsProbs: List<Float>,
        val fps: Float,
        val step: Int,
        val segStep: Int,
        val summary: String,
        val threshold: Float,
        val playbackSize: Int,
    ) {
        fun infoIndices(): List<Int> = PlaybackPolicy.informativeIndices(clsProbs, threshold)
    }

    private data class PendingFrame(
        val index: Long,
        val origFile: File,
        val bgrWork: Mat,
    )

    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) processVideo(uri) else setBusy(false)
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
        spinPlaybackRes = findViewById(R.id.spinPlaybackRes)
        spinThreshold = findViewById(R.id.spinThreshold)
        val fpsAdapter = ArrayAdapter.createFromResource(
            this, R.array.fps_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinSegFps.adapter = fpsAdapter
        spinClsFps.adapter = fpsAdapter
        spinSegFps.setSelection(DEFAULT_SEG_FPS_INDEX)
        spinClsFps.setSelection(DEFAULT_CLS_FPS_INDEX)
        val resolutionAdapter = ArrayAdapter.createFromResource(
            this, R.array.playback_resolution_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinPlaybackRes.adapter = resolutionAdapter
        spinPlaybackRes.setSelection(DEFAULT_PLAYBACK_RES_INDEX)
        val thresholdAdapter = ArrayAdapter.createFromResource(
            this, R.array.threshold_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinThreshold.adapter = thresholdAdapter
        spinThreshold.setSelection(DEFAULT_THRESHOLD_INDEX)
        val playbackListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?, view: View?, position: Int, id: Long
            ) {
                restartWithPlaybackParameters()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
        spinPlaybackRes.onItemSelectedListener = playbackListener
        spinThreshold.onItemSelectedListener = playbackListener

        btnPickVideo.setOnClickListener {
            spinSegFps.isEnabled = true
            spinClsFps.isEnabled = true
            pickVideo.launch("video/*")
        }
        btnReplay.isEnabled = false
        btnReplay.setOnClickListener {
            val r = lastResult
            if (r != null && !playing) {
                try {
                    playVideo(r)
                } catch (e: Throwable) {
                    playbackFailed(e)
                }
            }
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
        stopPlayback()
        clearAnnotationCache()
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
        val playbackSizeSel = (spinPlaybackRes.selectedItem as String).toInt()
        val thresholdSel = (spinThreshold.selectedItem as String).toFloat()
        stopPlayback()
        lastResult = null
        clearAnnotationCache()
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
                val dir = File(
                    File(cacheDir, "video_annotations"), "run_${System.nanoTime()}"
                )
                if (!dir.mkdirs()) throw IllegalStateException("could not create $dir")
                annotationDir = dir
                AppLog.log("annotation cache: ${dir.absolutePath}")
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
                AppLog.log(
                    "metadata: durationMs=$durMs fps=$fps rotation=$rotation segFps=$segFpsSel " +
                        "clsFps=$clsFpsSel playbackSize=$playbackSizeSel threshold=$thresholdSel"
                )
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
                val rotW = if (rotation % 180 != 0) fh else fw
                val rotH = if (rotation % 180 != 0) fw else fh
                val origDispW = STORE_DISP_W
                val origDispH = (rotH * STORE_DISP_W.toDouble() / rotW).roundToInt().coerceAtLeast(1)
                val probDispW = PROB_DISP_W
                val probDispH = (rotH * PROB_DISP_W.toDouble() / rotW).roundToInt().coerceAtLeast(1)
                val durationUs = vinfo.durationUs.takeIf { it > 0L } ?: (durMs * 1000L)
                val nTotal = (durationUs / 1_000_000.0 * fps).roundToInt().coerceAtLeast(1)
                // cls is capped at MAX_FRAMES and seg at MAX_SEG_FRAMES on long videos
                val clsCapStep = (nTotal + MAX_FRAMES - 1) / MAX_FRAMES
                val segCapStep = (nTotal + MAX_SEG_FRAMES - 1) / MAX_SEG_FRAMES
                val step = maxOf(
                    (fps / clsFpsSel).roundToInt().coerceAtLeast(1),
                    clsCapStep
                )
                val segStep = maxOf(
                    (fps / segFpsSel).roundToInt().coerceAtLeast(1),
                    segCapStep,
                    1
                )
                val nFrames = (nTotal + step - 1) / step       // cls frames
                val nSeg = (nTotal + segStep - 1) / segStep     // seg masks
                AppLog.log(
                    "params: decode=${decodeW}x${decodeH} work=${workW}x${workH} " +
                        "store=${origDispW}x${origDispH} prob=${probDispW}x${probDispH} " +
                        "model=${MODEL_INPUT}px nTotal=$nTotal segStep=$segStep " +
                        "(~${fps / segStep}fps, nSeg=$nSeg) step=$step " +
                        "(~${fps / step}fps, nFrames=$nFrames)"
                )

                val sums = mutableMapOf<String, Double>()
                val counts = mutableMapOf<String, Int>()
                var frameErrors = 0

                val probHalf = Array<FloatArray?>(nSeg) { null }
                val probDisp = Array<FloatArray?>(nSeg) { null }
                val origDisp = ArrayList<File>()
                val lensCrops = ArrayList<File>()
                val clsProbs = ArrayList<Float>()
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
                                    cropBitmap, STORE_CROP_DISP, STORE_CROP_DISP, true
                                )
                                val lensFile = try {
                                    writeJpeg(
                                        scaledCrop,
                                        File(
                                            annotationDir
                                                ?: throw IllegalStateException("annotation cache is unavailable"),
                                            "lens_${frame.index}.jpg"
                                        )
                                    )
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
                                origDisp.add(frame.origFile)
                                lensCrops.add(lensFile)
                                clsProbs.add(p)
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
                                        val sideDisp = minOf(probDispW, probDispH)
                                        val sqMat = Mat()
                                        val dpMat = Mat.zeros(probDispH, probDispW, CvType.CV_32FC1)
                                        val halfMat = Mat()
                                        try {
                                            Imgproc.resize(
                                                frameProb, sqMat,
                                                Size(sideDisp.toDouble(), sideDisp.toDouble())
                                            )
                                            val dpRoi = dpMat.submat(
                                                (probDispH - sideDisp) / 2,
                                                (probDispH + sideDisp) / 2,
                                                (probDispW - sideDisp) / 2,
                                                (probDispW + sideDisp) / 2
                                            )
                                            try {
                                                sqMat.copyTo(dpRoi)
                                            } finally {
                                                dpRoi.release()
                                            }
                                            val dp = FloatArray(probDispH * probDispW)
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
                                    probDisp[k] = FloatArray(probDispH * probDispW)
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
                                val cacheStart = System.nanoTime()
                                val scaledOrig = Bitmap.createScaledBitmap(
                                    rotated, origDispW, origDispH, true
                                )
                                val origFile = try {
                                    writeJpeg(
                                        scaledOrig,
                                        File(
                                            annotationDir
                                                ?: throw IllegalStateException("annotation cache is unavailable"),
                                            "orig_${idx}.jpg"
                                        )
                                    )
                                } finally {
                                    if (scaledOrig !== rotated) scaledOrig.recycle()
                                }
                                acc("orig JPEG cache", sums, counts, cacheStart)
                                val frame = PendingFrame(idx, origFile, work)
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
                            probDisp[k] = FloatArray(probDispH * probDispW)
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
                val storageBytes = origDisp.sumOf { it.length() } +
                    lensCrops.sumOf { it.length() }
                val summary = sums.entries.joinToString("\n") { (lbl, s) ->
                    val n = counts[lbl]!!
                    "$lbl:  mean %.2f ms  (n=$n)".format(s / n)
                } + "\nfps=$fps  decoded=${decodeResult.decodedFrames}  converted=${decodeResult.convertedFrames}  " +
                    "cls: ${clsProbs.size}/$nTotal (step=$step, ~${fps / step}fps)  " +
                    "seg: $nSeg masks (segStep=$segStep, ~${fps / segStep}fps)  frameErrors=$frameErrors" +
                    "\ncls prob:  mean %.3f  min %.3f  max %.3f".format(
                        meanCls, clsProbs.minOrNull() ?: 0f, clsProbs.maxOrNull() ?: 0f
                    ) +
                    "\nJPEG storage: %.1f MiB".format(storageBytes / 1_048_576.0) +
                    "\nprocessing total:  $wallMs ms" +
                    "\nlog: $logPath"
                val result = VideoResult(
                    origDisp, origDispW, origDispH,
                    probDisp.map { it!! }, probDispW, probDispH,
                    lensCrops, clsProbs, fps, step, segStep, summary,
                    thresholdSel, playbackSizeSel
                )
                lastResult = result
                AppLog.log("summary: " + playbackSummary(result).replace("\n", " | "))
                playVideo(result)
            } catch (e: Throwable) {
                // Throwable (not just Exception): an Error in this thread would otherwise
                // kill the whole process silently (app "returns to home screen")
                stopPlayback()
                lastResult = null
                clearAnnotationCache()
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
    private fun writeJpeg(bmp: Bitmap, file: File): File {
        FileOutputStream(file).use { out ->
            if (!bmp.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)) {
                throw IllegalStateException("JPEG compression failed for $file")
            }
        }
        return file
    }

    private fun clearAnnotationCache() {
        val dir = annotationDir ?: return
        annotationDir = null
        if (!dir.deleteRecursively() && dir.exists()) {
            AppLog.error("could not delete annotation cache: ${dir.absolutePath}")
        }
    }

    private fun playbackSummary(res: VideoResult): String {
        val informative = res.infoIndices()
        val total = res.clsProbs.size
        return res.summary +
            "\nplayback: ${res.playbackSize}px  |  threshold: %.2f  |  informative: %d/%d (%.0f%%)".format(
                res.threshold, informative.size, total,
                100.0 * informative.size / total.coerceAtLeast(1)
            )
    }

    private fun restartWithPlaybackParameters() {
        val current = lastResult ?: return
        val threshold = (spinThreshold.selectedItem as? String)?.toFloatOrNull() ?: return
        val playbackSize = (spinPlaybackRes.selectedItem as? String)?.toIntOrNull() ?: return
        if (current.threshold == threshold && current.playbackSize == playbackSize) return
        val updated = current.copy(threshold = threshold, playbackSize = playbackSize)
        lastResult = updated
        AppLog.log(
            "reusing cached annotations: threshold=$threshold playbackSize=$playbackSize " +
                "informative=${updated.infoIndices().size} segRerun=false clsRerun=false decodeRerun=false"
        )
        try {
            playVideo(updated)
        } catch (e: Throwable) {
            playbackFailed(e)
        }
    }

    private fun stopPlayback() {
        playRunnable?.let { handler.removeCallbacks(it) }
        playRunnable = null
        playing = false
        overlayRenderer?.release()
        overlayRenderer = null
    }

    private fun decodeScaledJpeg(
        file: File,
        sourceW: Int,
        sourceH: Int,
        targetW: Int,
        targetH: Int,
    ): Bitmap {
        val bytes = file.readBytes()
        val sampleSize = PlaybackPolicy.jpegSampleSize(sourceW, sourceH, targetW, targetH)
        val options = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
            ?: throw IllegalStateException("could not decode cached JPEG")
        if (decoded.width == targetW && decoded.height == targetH) return decoded
        val scaled = Bitmap.createScaledBitmap(decoded, targetW, targetH, true)
        if (scaled !== decoded) decoded.recycle()
        return scaled
    }

    private fun playVideo(res: VideoResult) {
        stopPlayback()
        val origDisp = res.origDisp
        if (origDisp.isEmpty()) {
            setBusy(false)
            return
        }
        val nFrames = origDisp.size
        val step = res.step
        val nTicks = nFrames * step
        val probDisp = res.probDisp
        val nMasks = probDisp.size
        val fps = res.fps
        val segStep = res.segStep
        val dispW = res.playbackSize
        val dispH = PlaybackPolicy.playbackHeight(res.origW, res.origH, dispW)
        val infoIdx = res.infoIndices()
        val renderer = OverlayRenderer(ContextCompat.getColor(this, R.color.mask_green))
        overlayRenderer = renderer
        playing = true
        runOnUiThread {
            setBusy(true)
            txtResult.setText(R.string.playing_video)
            txtTimings.text = playbackSummary(res)
            imgVideoInfo.setImageDrawable(null)
            var tick = 0
            var infoPtr = 0
            var curI = -1
            var curOrig: Bitmap? = null
            var curCrop: Bitmap? = null
            var curInfoI = -1
            var curInfo: Bitmap? = null
            val runnable = object : Runnable {
                override fun run() {
                    try {
                        val i = (tick / step).coerceAtMost(nFrames - 1)
                        val k = (tick / segStep).coerceAtMost(nMasks - 1)
                        val k1 = (k + 1).coerceAtMost(nMasks - 1)
                        val a = ((tick - k * segStep).toFloat() / segStep).coerceIn(0f, 1f)
                        if (i != curI) {
                            curOrig?.recycle()
                            curCrop?.recycle()
                            curOrig = decodeScaledJpeg(
                                origDisp[i], res.origW, res.origH, dispW, dispH
                            )
                            curCrop = decodeScaledJpeg(
                                res.lensCrops[i], STORE_CROP_DISP, STORE_CROP_DISP,
                                res.playbackSize, res.playbackSize
                            )
                            curI = i
                        }
                        val overlay = renderer.render(
                            curOrig!!, probDisp[k], probDisp[k1], res.probW, res.probH, a
                        )
                        imgVideoOrig.setImageBitmap(overlay)
                        imgVideoCrop.setImageBitmap(curCrop)
                        while (infoPtr < infoIdx.size && infoIdx[infoPtr] <= i) infoPtr++
                        if (infoPtr > 0) {
                            val ii = infoIdx[infoPtr - 1]
                            if (ii != curInfoI) {
                                curInfo?.recycle()
                                curInfo = decodeScaledJpeg(
                                    res.lensCrops[ii], STORE_CROP_DISP, STORE_CROP_DISP,
                                    res.playbackSize, res.playbackSize
                                )
                                curInfoI = ii
                            }
                            imgVideoInfo.setImageBitmap(curInfo)
                        } else {
                            imgVideoInfo.setImageDrawable(null)
                        }
                        tick++
                        if (tick < nTicks) {
                            handler.postDelayed(this, (1000L / fps).toLong().coerceAtLeast(1L))
                        } else {
                            playing = false
                            playRunnable = null
                            renderer.release()
                            if (overlayRenderer === renderer) overlayRenderer = null
                            setBusy(false)
                            txtResult.setTextColor(
                                ContextCompat.getColor(this@VideoActivity, R.color.teal_700)
                            )
                            txtResult.setText(R.string.replay_hint)
                        }
                    } catch (e: Throwable) {
                        playbackFailed(e)
                    }
                }
            }
            playRunnable = runnable
            handler.post(runnable)
        }
    }

    private fun playbackFailed(error: Throwable) {
        AppLog.error("playback failed", error)
        stopPlayback()
        runOnUiThread {
            setBusy(false)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = getString(
                R.string.playback_error, error.javaClass.simpleName, error.message
            )
        }
    }

    private fun setBusy(busy: Boolean) {
        val hasResult = lastResult != null
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnPickVideo.isEnabled = !busy
        btnReplay.isEnabled = !busy && hasResult
        spinSegFps.isEnabled = PlaybackPolicy.processingFpsEnabled(busy, hasResult)
        spinClsFps.isEnabled = PlaybackPolicy.processingFpsEnabled(busy, hasResult)
        spinPlaybackRes.isEnabled = PlaybackPolicy.playbackParametersEnabled(busy, hasResult)
        spinThreshold.isEnabled = PlaybackPolicy.playbackParametersEnabled(busy, hasResult)
    }

    private companion object {
        const val MODEL_INPUT = 128
        const val MAX_FRAMES = 900
        const val MAX_SEG_FRAMES = 300
        const val STORE_CROP_DISP = 512
        const val STORE_DISP_W = 512
        const val PROB_DISP_W = 128
        const val JPEG_QUALITY = 85
        const val DEFAULT_SEG_FPS_INDEX = 3
        const val DEFAULT_CLS_FPS_INDEX = 5
        const val DEFAULT_PLAYBACK_RES_INDEX = 0
        const val DEFAULT_THRESHOLD_INDEX = 9
    }
}

package com.example.drretina

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.core.content.ContextCompat
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.io.File
import kotlin.math.roundToInt

class VideoActivity : AppCompatActivity() {

    private lateinit var pipeline: Pipeline
    private lateinit var btnPickVideo: Button
    private lateinit var btnReplay: Button
    private lateinit var progress: ProgressBar
    private lateinit var analysisProgress: ProgressBar
    private lateinit var txtResult: TextView
    private lateinit var txtTimings: TextView
    private lateinit var imgVideoOrig: ImageView
    private lateinit var imgVideoCrop: ImageView
    private lateinit var imgVideoInfo: ImageView
    private lateinit var spinSegFps: Spinner
    private lateinit var spinClsFps: Spinner
    private lateinit var spinThreshold: Spinner

    @Volatile
    private var playing = false

    @Volatile
    private var lastResult: VideoResult? = null

    private var analysisThread: Thread? = null
    private var playbackThread: Thread? = null
    private var playbackRenderer: PlaybackFrameRenderer? = null
    private var playbackDisplayCanvas: Canvas? = null
    private var playbackDisplayBitmap: Bitmap? = null
    private var currentCrop: Bitmap? = null
    private var currentInfo: Bitmap? = null
    private val playbackLock = Any()

    @Volatile
    private var playbackGeneration = 0L

    @Volatile
    private var playbackCancelled = false

    @Volatile
    private var destroyed = false

    private var modelsReady = false

    @Volatile
    private var annotationDir: File? = null

    /** Guards against infinite recursion when programmatically updating fps spinners. */
    private var updatingFpsSpinners = false

    private data class VideoResult(
        val uri: Uri,
        val predictionsFile: File,
        val fps: Float,
        val step: Int,
        val segStep: Int,
        val rotation: Int,
        val decodeW: Int,
        val decodeH: Int,
        val frameW: Int,
        val frameH: Int,
        val padSide: Int,
        val xOffset: Int,
        val yOffset: Int,
        val summary: String,
        val threshold: Float,
    )

    private data class PendingFrame(
        val index: Long,
        val ptsUs: Long,
        val bgrWork: Mat,
    )

    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) processVideo(uri) else setBusy(false)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val launchVideoUri = if (savedInstanceState == null) {
            intent.getStringExtra(EXTRA_VIDEO_URI)?.let(Uri::parse)
        } else {
            null
        }
        intent.removeExtra(EXTRA_VIDEO_URI)
        setContentView(R.layout.activity_video)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        btnPickVideo = findViewById(R.id.btnPickVideo)
        btnReplay = findViewById(R.id.btnReplay)
        progress = findViewById(R.id.progressRunning)
        analysisProgress = findViewById(R.id.progressAnalysis)
        txtResult = findViewById(R.id.txtResult)
        txtTimings = findViewById(R.id.txtTimings)
        imgVideoOrig = findViewById(R.id.imgVideoOrig)
        imgVideoCrop = findViewById(R.id.imgVideoCrop)
        imgVideoInfo = findViewById(R.id.imgVideoInfo)
        spinSegFps = findViewById(R.id.spinSegFps)
        spinClsFps = findViewById(R.id.spinClsFps)
        spinThreshold = findViewById(R.id.spinThreshold)

        val fpsAdapter = ArrayAdapter.createFromResource(
            this, R.array.fps_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinSegFps.adapter = fpsAdapter
        spinClsFps.adapter = fpsAdapter
        spinSegFps.setSelection(DEFAULT_SEG_FPS_INDEX)
        spinClsFps.setSelection(DEFAULT_CLS_FPS_INDEX)

        // ─── FPS slider coupling: enforce seg FPS <= cls FPS ───
        // Seg masks are interpolated for cls frames, so seg must sample at the
        // same or lower rate than cls. When one slider would violate this,
        // the other slider jumps to maintain the invariant.
        val fpsValues = resources.getStringArray(R.array.fps_options).map { it.toFloat() }

        fun findFpsIndex(value: Float): Int =
            fpsValues.indexOfFirst { it == value }.coerceAtLeast(0)

        spinSegFps.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?, view: View?, position: Int, id: Long
            ) {
                if (updatingFpsSpinners) return
                val segFps = fpsValues[position]
                val clsFps = fpsValues[spinClsFps.selectedItemPosition]
                if (segFps > clsFps) {
                    // Seg FPS exceeds cls FPS — raise cls to match seg.
                    updatingFpsSpinners = true
                    spinClsFps.setSelection(position)
                    updatingFpsSpinners = false
                    AppLog.log("fps coupling: seg=$segFps > cls=$clsFps, raised cls to $segFps")
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        spinClsFps.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?, view: View?, position: Int, id: Long
            ) {
                if (updatingFpsSpinners) return
                val clsFps = fpsValues[position]
                val segFps = fpsValues[spinSegFps.selectedItemPosition]
                if (clsFps < segFps) {
                    // Cls FPS below seg FPS — lower seg to match cls.
                    updatingFpsSpinners = true
                    spinSegFps.setSelection(position)
                    updatingFpsSpinners = false
                    AppLog.log("fps coupling: cls=$clsFps < seg=$segFps, lowered seg to $clsFps")
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        val thresholdAdapter = ArrayAdapter.createFromResource(
            this, R.array.threshold_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spinThreshold.adapter = thresholdAdapter
        spinThreshold.setSelection(DEFAULT_THRESHOLD_INDEX)
        spinThreshold.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?, view: View?, position: Int, id: Long
            ) {
                restartWithThreshold()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        btnPickVideo.setOnClickListener {
            spinSegFps.isEnabled = pipeline.modelOption == ModelOption.TWO_STAGE
            spinClsFps.isEnabled = true
            pickVideo.launch("video/*")
        }
        btnReplay.isEnabled = false
        btnReplay.setOnClickListener {
            val result = lastResult
            if (result != null && !playing) startPlayback(result)
        }

        try {
            pipeline = Pipeline(this)
            pipeline.loadModels(MODEL_INPUT)
            spinSegFps.isEnabled = pipeline.modelOption == ModelOption.TWO_STAGE
            if (pipeline.modelOption == ModelOption.EARLY_ROI) {
                spinSegFps.setSelection(spinClsFps.selectedItemPosition)
            }
            modelsReady = true
            txtResult.setText(R.string.ready)
            txtTimings.text = "models: ${pipeline.loadedModelNames()}"
        } catch (e: VideoError) {
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = "Startup error: ${e.message}"
            AppLog.error("startup failed", e)
        } catch (e: Exception) {
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = "Startup error: ${e.javaClass.simpleName}: ${e.message}\n" +
                "assets present: ${assets.list("")?.joinToString() ?: "<none>"}"
            AppLog.error("startup failed", e)
        }
        if (launchVideoUri != null && modelsReady) {
            processVideo(launchVideoUri)
        }
    }

    override fun onDestroy() {
        destroyed = true
        analysisThread?.interrupt()
        stopPlayback()
        val worker = analysisThread
        if (worker != null && worker !== Thread.currentThread()) worker.join(1000)
        if (worker == null || !worker.isAlive) {
            clearAnnotationCache()
            if (::pipeline.isInitialized) pipeline.close()
        }
        AppLog.close()
        super.onDestroy()
    }

    private fun acc(
        label: String,
        sums: MutableMap<String, Double>,
        counts: MutableMap<String, Int>,
        t0nano: Long,
    ) {
        sums[label] = (sums[label] ?: 0.0) + (System.nanoTime() - t0nano) / 1_000_000.0
        counts[label] = (counts[label] ?: 0) + 1
    }

    private fun orient(bmp: Bitmap, rotation: Int): Bitmap {
        if (rotation == 0) return bmp
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    }

    /**
     * Parses a frame rate string from metadata into a Float.
     * Handles various formats seen across devices:
     *   "30" → 30.0
     *   "30.0" → 30.0
     *   "30.000000" → 30.0
     *   "30 fps" → 30.0
     *   "30/1" → 30.0 (ratio format)
     *   "30000/1001" → 29.97 (NTSC ratio)
     * Returns null if the string cannot be parsed into a valid positive FPS.
     */
    private fun parseFpsString(raw: String?): Float? {
        if (raw.isNullOrBlank()) return null
        val trimmed = raw.trim()

        // Try direct float parse first (handles "30", "30.0", "30.000000")
        trimmed.toFloatOrNull()?.let {
            if (it > 0f && it.isFinite()) return it
        }

        // Try ratio format "num/den" (e.g., "30000/1001" → 29.97)
        if (trimmed.contains('/')) {
            val parts = trimmed.split('/')
            if (parts.size == 2) {
                val num = parts[0].trim().toFloatOrNull()
                val den = parts[1].trim().toFloatOrNull()
                if (num != null && den != null && den > 0f) {
                    val result = num / den
                    if (result > 0f && result.isFinite()) return result
                }
            }
        }

        // Try extracting leading numeric portion (e.g., "30 fps" → "30")
        val numericPrefix = trimmed.takeWhile { it.isDigit() || it == '.' }
        if (numericPrefix.isNotEmpty()) {
            numericPrefix.toFloatOrNull()?.let {
                if (it > 0f && it.isFinite()) return it
            }
        }

        return null
    }

    private fun processVideo(uri: Uri) {
        val clsFpsSel = (spinClsFps.selectedItem as String).toFloat().coerceAtLeast(1f)
        val segFpsSel = if (pipeline.modelOption == ModelOption.EARLY_ROI) {
            clsFpsSel
        } else {
            (spinSegFps.selectedItem as String).toFloat().coerceAtLeast(1f)
        }
        val thresholdSel = (spinThreshold.selectedItem as String).toFloat()

        // Validate: seg FPS must be <= cls FPS. The sliders enforce this, but
        // validate here too as defense-in-depth. Seg masks are interpolated
        // for cls frames — seg must sample at the same or lower rate.
        if (segFpsSel > clsFpsSel) {
            val error = VideoError.SegFpsExceedsClsFps(segFpsSel, clsFpsSel)
            AppLog.error("fps validation failed", error)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
            txtResult.text = error.message
            return
        }

        stopPlayback()
        lastResult = null
        clearAnnotationCache()
        analysisProgress.progress = 0
        analysisProgress.visibility = View.VISIBLE
        setBusy(true)
        txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
        txtResult.setText(R.string.extracting_video)
        txtTimings.text = ""

        val worker = Thread {
            val wall0 = System.nanoTime()
            fun elapsedS() = (System.nanoTime() - wall0) / 1_000_000_000
            val logPath = AppLog.start(this, "video")
            AppLog.log("uri=$uri")
            runOnUiThread {
                if (!destroyed) txtTimings.text = getString(R.string.log_writing, logPath)
            }

            // Hoist key params before the try block so they're accessible in catch blocks.
            // (Kotlin scopes try-block variables to the block only, unlike Java.)
            var oomDurationSec = 0.0
            var oomNTotal = 0
            var oomSegStep = 0
            var oomClsStep = 0

            try {
                val dir = File(cacheDir, "video_annotations/run_${System.nanoTime()}")
                if (!dir.mkdirs() && !dir.isDirectory) {
                    throw VideoError.AnalysisFailed(
                        IllegalStateException("could not create $dir")
                    )
                }
                annotationDir = dir
                AppLog.log("prediction cache: ${dir.absolutePath}")

                // ---- Metadata extraction — fail fast on missing/unreliable values ----
                val meta = MediaMetadataRetriever()
                try {
                    meta.setDataSource(this, uri)

                    val durMs = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                        ?.toLongOrNull() ?: 0L
                    if (durMs <= 0L) {
                        AppLog.fallback("duration metadata unavailable from MediaMetadataRetriever")
                    }

                    // FPS detection — matches server convention
                    // (informative_frames/extract_inf_frames.py:208-211):
                    //   1. Try metadata FPS
                    //   2. Try track FPS (MediaExtractor)
                    //   3. Fall back to 30.0 with a logged warning
                    // All fallbacks are logged — never silent.
                    val fpsStr = meta.extractMetadata(
                        MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE
                    )
                    // Log the raw value for debugging — some devices return
                    // unexpected formats like "30 fps" or "30/1" instead of "30.0".
                    AppLog.log("fps raw metadata: '${fpsStr ?: "<null>"}'")
                    val metadataFps = parseFpsString(fpsStr)

                    val rotationStr = meta.extractMetadata(
                        MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION
                    )
                    val rotation = rotationStr?.toIntOrNull() ?: 0
                    if (rotationStr == null) {
                        AppLog.fallback("rotation metadata unavailable, assuming 0 degrees")
                    }

                    // ---- Probe the video track — validates mime, dimensions ----
                    val vinfo = SequentialVideoDecoder.probe(this, uri)
                    AppLog.log(
                        "track: mime=${vinfo.mime} ${vinfo.width}x${vinfo.height} " +
                            "durationUs=${vinfo.durationUs} frameRate=${vinfo.frameRate}"
                    )

                    // Resolve FPS: metadata → track → 30.0 fallback (server convention).
                    val fps: Float
                    when {
                        metadataFps != null && vinfo.frameRate > 0f -> {
                            if (kotlin.math.abs(metadataFps - vinfo.frameRate) > FPS_CROSSCHECK_TOLERANCE) {
                                AppLog.fallback(
                                    "fps mismatch: metadata=$metadataFps track=${vinfo.frameRate}, " +
                                        "using metadata (server convention: trust primary source)"
                                )
                            } else {
                                AppLog.optimization("fps cross-check passed: metadata=$metadataFps track=${vinfo.frameRate}")
                            }
                            fps = metadataFps
                            AppLog.log("fps source: MediaMetadataRetriever=$fps")
                        }
                        metadataFps != null -> {
                            fps = metadataFps
                            AppLog.log("fps source: MediaMetadataRetriever=$fps (track FPS unavailable)")
                        }
                        vinfo.frameRate > 0f -> {
                            fps = vinfo.frameRate
                            AppLog.fallback(
                                "fps metadata unavailable, using track FPS=$fps " +
                                    "(server convention: extract_inf_frames.py falls back similarly)"
                            )
                        }
                        else -> {
                            fps = DEFAULT_FPS
                            AppLog.fallback(
                                "fps unavailable from both metadata and track, " +
                                    "falling back to $DEFAULT_FPS fps " +
                                    "(matches server: extract_inf_frames.py:210 'falling back to 30.0')"
                            )
                        }
                    }

                    AppLog.log(
                        "metadata: durationMs=$durMs fps=$fps rotation=$rotation " +
                            "segFps=$segFpsSel clsFps=$clsFpsSel threshold=$thresholdSel"
                    )

                    val analysis = VideoGeometry.analysis(
                        vinfo.width, vinfo.height, rotation, MODEL_INPUT
                    )
                    val decodeW = analysis.decodeW
                    val decodeH = analysis.decodeH
                    val frameW = analysis.frameW
                    val frameH = analysis.frameH
                    val padSide = analysis.padSide
                    val xOffset = analysis.xOffset
                    val yOffset = analysis.yOffset
                    val maskW = pipeline.segSize
                    val maskH = pipeline.segSize
                    if (padSide != maskW || padSide != maskH) {
                        throw VideoError.AnalysisFailed(
                            IllegalStateException(
                                "Geometry mismatch: padSide=$padSide but model mask is ${maskW}x$maskH"
                            )
                        )
                    }

                    val playbackDecodeW = vinfo.width / 2
                    val playbackDecodeH = vinfo.height / 2
                    if (playbackDecodeW <= 0 || playbackDecodeH <= 0) {
                        throw VideoError.InvalidFrameDimensions(vinfo.width, vinfo.height)
                    }
                    val playbackFrameW =
                        if (rotation % 180 != 0) playbackDecodeH else playbackDecodeW
                    val playbackFrameH =
                        if (rotation % 180 != 0) playbackDecodeW else playbackDecodeH
                    val playbackPadSide = maxOf(playbackFrameW, playbackFrameH)
                    val playbackXOffset = (playbackPadSide - playbackFrameW) / 2
                    val playbackYOffset = (playbackPadSide - playbackFrameH) / 2

                    val durationUs = if (vinfo.durationUs > 0L) {
                        vinfo.durationUs
                    } else {
                        AppLog.fallback(
                            "duration from MediaExtractor unavailable (${vinfo.durationUs}), " +
                                "falling back to MediaMetadataRetriever (${durMs}ms)"
                        )
                        durMs * 1000L
                    }
                    if (durationUs <= 0L) {
                        throw VideoError.AnalysisFailed(
                            IllegalStateException(
                                "Cannot determine video duration (extractor=${vinfo.durationUs}, metadata=${durMs}ms)"
                            )
                        )
                    }

                    val nTotal = (durationUs / 1_000_000.0 * fps).roundToInt().coerceAtLeast(1)
                    val durationSec = durationUs / 1_000_000.0

                    val step = PlaybackPolicy.processingStep(fps, clsFpsSel)
                    val segStep = PlaybackPolicy.processingStep(fps, segFpsSel)
                    val nFrames = PlaybackPolicy.sampleCount(nTotal, step)
                    val nSeg = PlaybackPolicy.sampleCount(nTotal, segStep)

                    // Store for OOM error reporting in catch block.
                    oomDurationSec = durationSec
                    oomNTotal = nTotal
                    oomSegStep = segStep
                    oomClsStep = step

                    // ---- Soft warning for long videos — estimate and inform, don't block ----
                    // Compute estimated resource usage so the user can make an informed decision.
                    val estimatedPendingMax = calculateMaxPending(segStep, step)
                    val estimatedPendingMemKiB = estimatedPendingMax * padSide * padSide * 3 / 1024
                    val estimatedCsvKiB = (nSeg * 80 + nFrames * 120) / 1024  // rough bytes/row
                    val directModel = pipeline.modelOption == ModelOption.EARLY_ROI
                    val estimatedSegInferences = if (directModel) 0 else nSeg
                    val estimatedClsInferences = nFrames
                    val inferenceEstimate = if (directModel) {
                        "$nFrames direct"
                    } else {
                        "$estimatedSegInferences seg + $estimatedClsInferences cls"
                    }

                    AppLog.log(
                        "params: analysisDecode=${decodeW}x${decodeH} " +
                            "analysisFrame=${frameW}x${frameH} padded=${padSide}x${padSide} " +
                            "offset=$xOffset,$yOffset playbackDecode=${playbackDecodeW}x${playbackDecodeH} " +
                            "playbackPadded=${playbackPadSide}x${playbackPadSide} " +
                            "model=${MODEL_INPUT}px nTotal=$nTotal segStep=$segStep " +
                            "(~${fps / segStep}fps, expectedSeg=$nSeg) step=$step " +
                            "(~${fps / step}fps, expectedCls=$nFrames)"
                    )
                    AppLog.log(
                        "estimate: duration=${"%.1f".format(durationSec)}s frames=$nTotal " +
                            "inferences=$inferenceEstimate " +
                            "maxPending=$estimatedPendingMax (~${estimatedPendingMemKiB}KiB) " +
                            "csv/~${estimatedCsvKiB}KiB"
                    )

                    // Warn (but don't block) if the video is large.
                    if (durationSec > WARN_DURATION_SEC || nTotal > WARN_FRAMES) {
                        AppLog.fallback(
                            "large video: ${"%.1f".format(durationSec)}s/$nTotal frames " +
                                "exceeds soft warning threshold (${WARN_DURATION_SEC}s/${WARN_FRAMES})"
                        )
                        runOnUiThread {
                            if (!destroyed) {
                                txtTimings.text =
                                    "Long video (${"%.0f".format(durationSec / 60)}min, ~$nTotal frames)\n" +
                                    "Estimated: $inferenceEstimate inferences\n" +
                                    "Memory: ~${estimatedPendingMemKiB}KiB pending + ~${estimatedCsvKiB}KiB CSV\n" +
                                    "Processing will continue — if it fails, try lower fps or trim the video."
                            }
                        }
                    }

                    // Fail fast if the pending queue would be unreasonably large.
                    // This happens when seg FPS is much lower than cls FPS.
                    if (estimatedPendingMax > MAX_PENDING_FRAMES) {
                        throw VideoError.PendingQueueOverflow(
                            estimatedPendingMax,
                            MAX_PENDING_FRAMES,
                            segStep,
                            step,
                        )
                    }

                    val predictionsFile = File(dir, "predictions.csv")
                    val predictionWriter = PredictionCsvWriter(predictionsFile)
                    val segMasks = SegMaskWindow()
                    if (directModel) {
                        AppLog.log("early ROI: one inference per sampled frame; no mask window or second classifier")
                    } else {
                        AppLog.optimization(
                            "seg mask window: retaining only 2 most recent ${pipeline.segSize}x${pipeline.segSize} " +
                                "probability masks (~${2 * pipeline.segSize * pipeline.segSize * 4 / 1024} KiB)"
                        )
                    }
                    val pending = ArrayDeque<PendingFrame>()
                    val sums = mutableMapOf<String, Double>()
                    val counts = mutableMapOf<String, Int>()
                    var segCount = 0
                    var clsCount = 0
                    var postedProgress = 0

                    fun postAnalysisProgress(percent: Int) {
                        if (percent == postedProgress) return
                        postedProgress = percent
                        runOnUiThread {
                            if (!destroyed && percent > analysisProgress.progress) {
                                analysisProgress.progress = percent
                            }
                        }
                    }

                    fun updateAnalysisProgress() {
                        postAnalysisProgress(
                            PlaybackPolicy.extractionProgress(
                                segCount,
                                clsCount,
                                nSeg,
                                nFrames,
                            )
                        )
                    }

                    fun normalizeEllipse(ellipse: EllipseParams?): EllipseParams? =
                        ellipse?.normalized(padSide, padSide)

                    fun processCls(
                        frame: PendingFrame,
                        direct: Pipeline.DirectFramePrediction? = null,
                    ) {
                        val idx = frame.index
                        if (direct != null) {
                            predictionWriter.writeSeg(
                                SegPrediction(idx, frame.ptsUs, direct.ellipse)
                            )
                            predictionWriter.writeCls(
                                ClsPrediction(
                                    idx,
                                    frame.ptsUs,
                                    direct.ellipse,
                                    direct.crop,
                                    direct.probability,
                                )
                            )
                            segCount++
                            clsCount++
                            updateAnalysisProgress()
                            AppLog.log(
                                "direct frame idx=$idx ptsUs=${frame.ptsUs} " +
                                    "cls=${direct.probability} elapsed=${elapsedS()}s"
                            )
                            return
                        }
                        var t = System.nanoTime()
                        val k = (idx / segStep).toInt()
                        val a = ((idx - k.toLong() * segStep).toFloat() / segStep).coerceIn(0f, 1f)
                        val p0 = segMasks.get(k)
                        val p1 = if (a == 0f) p0 else segMasks.get(k + 1)
                        val interp = if (a == 0f) p0 else FloatArray(maskH * maskW) { j ->
                            (1 - a) * p0[j] + a * p1[j]
                        }
                        acc("mask interp @${maskW}x${maskH}", sums, counts, t)

                        t = System.nanoTime()
                        val probabilityMat = Mat(maskH, maskW, CvType.CV_32FC1)
                        val prediction = try {
                            probabilityMat.put(0, 0, interp)
                            pipeline.lensPredictionFromProb(probabilityMat)
                        } finally {
                            probabilityMat.release()
                        }
                        val mask = prediction.mask
                        acc("lens fit (CC+ellipse) per frame", sums, counts, t)

                        try {
                            val geometry = pipeline.cropGeometry(mask)
                            val ellipse = prediction.params
                            val hasLens = ellipse != null && geometry != null
                            if (a == 0f && idx % segStep == 0L) {
                                predictionWriter.writeSeg(
                                    SegPrediction(idx, frame.ptsUs, normalizeEllipse(ellipse))
                                )
                                segCount++
                            }

                            t = System.nanoTime()
                            val probability = if (hasLens) {
                                val crop = pipeline.cropFromMask(frame.bgrWork, mask, geometry!!)
                                try {
                                    val value = pipeline.clsProb(crop)
                                    acc("cls @${pipeline.clsSize} (CLAHE+ONNX) per frame", sums, counts, t)
                                    value
                                } finally {
                                    crop.release()
                                }
                            } else {
                                0f
                            }
                            val normalizedCrop = if (hasLens) {
                                NormalizedCrop(
                                    geometry!!.centerX / padSide,
                                    geometry.centerY / padSide,
                                    geometry.size.toDouble() / padSide,
                                )
                            } else {
                                null
                            }
                            predictionWriter.writeCls(
                                ClsPrediction(
                                    idx,
                                    frame.ptsUs,
                                    if (hasLens) normalizeEllipse(ellipse) else null,
                                    normalizedCrop,
                                    probability,
                                )
                            )
                            clsCount++
                            AppLog.log(
                                "frame idx=$idx ptsUs=${frame.ptsUs} cls=$probability " +
                                    "lens=$hasLens elapsed=${elapsedS()}s"
                            )
                            updateAnalysisProgress()
                        } finally {
                            mask.release()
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
                        AppLog.optimization(
                            "analysis decode: ${decodeW}x${decodeH} square-padded, " +
                                "frame filter segStep=$segStep step=$step " +
                                "(skips YUV conversion for non-sampled frames)"
                        )
                        decodeResult = SequentialVideoDecoder(this, uri).decode(
                            decodeW,
                            decodeH,
                            frameFilter = { _, idx -> idx % segStep == 0L || idx % step == 0L },
                            squarePadding = true,
                            shouldCancel = { destroyed },
                        ) { raw, ptsUs, idx ->
                            val isSeg = idx % segStep == 0L
                            val isCls = idx % step == 0L
                            var rotated: Bitmap? = null
                            var work: Mat? = null
                            var workTransferred = false
                            try {
                                rotated = orient(raw, rotation)
                                work = pipeline.bitmapToBgr(rotated)
                                if (work.rows() != padSide || work.cols() != padSide) {
                                    throw VideoError.AnalysisFailed(
                                        IllegalStateException(
                                            "Analysis decoder returned ${work.cols()}x${work.rows()} " +
                                                "frame, expected ${padSide}x$padSide"
                                        )
                                    )
                                }

                                var direct: Pipeline.DirectFramePrediction? = null
                                if (isSeg && directModel) {
                                    val t = System.nanoTime()
                                    direct = pipeline.directPredictSquare(work)
                                    acc("early ROI @${pipeline.directSize} (CLAHE+ONNX)", sums, counts, t)
                                } else if (isSeg) {
                                    val k = (idx / segStep).toInt()
                                    var t = System.nanoTime()
                                    val frameProb = pipeline.segProbModelInput(work)
                                    acc("seg @${pipeline.segSize} (ONNX)", sums, counts, t)
                                    t = System.nanoTime()
                                    try {
                                        if (!isCls) {
                                            val ellipse = pipeline.ellipseParamsFromProb(frameProb)
                                            predictionWriter.writeSeg(
                                                SegPrediction(idx, ptsUs, normalizeEllipse(ellipse))
                                            )
                                            segCount++
                                            updateAnalysisProgress()
                                        }
                                        if (frameProb.rows() != maskH || frameProb.cols() != maskW) {
                                            throw VideoError.AnalysisFailed(
                                                IllegalStateException(
                                                    "Seg probability mask is ${frameProb.cols()}x${frameProb.rows()}, " +
                                                        "expected ${maskW}x$maskH"
                                                )
                                            )
                                        }
                                        val probabilities = FloatArray(maskH * maskW)
                                        frameProb.get(0, 0, probabilities)
                                        segMasks.put(k, probabilities)
                                    } finally {
                                        frameProb.release()
                                    }
                                    acc("seg postproc->predictions", sums, counts, t)
                                    AppLog.log("seg k=$k idx=$idx done, elapsed=${elapsedS()}s")
                                    drainPending()
                                }

                                if (isCls) {
                                    if (directModel && direct == null) {
                                        throw VideoError.AnalysisFailed(
                                            IllegalStateException("Direct frame $idx has no five-output prediction")
                                        )
                                    }
                                    val frame = PendingFrame(idx, ptsUs, work)
                                    if (isSeg) {
                                        processCls(frame, direct)
                                    } else {
                                        // Runtime guard: fail if pending queue grows beyond safe limit.
                                        // This catches cases where the pre-estimation was wrong
                                        // (e.g., decoder delivered frames out of order).
                                        if (pending.size >= MAX_PENDING_FRAMES) {
                                            work.release()
                                            throw VideoError.PendingQueueOverflow(
                                                pending.size + 1,
                                                MAX_PENDING_FRAMES,
                                                segStep,
                                                step,
                                            )
                                        }
                                        pending.addLast(frame)
                                        workTransferred = true
                                    }
                                }
                            } catch (e: Throwable) {
                                AppLog.error("frame idx=$idx ptsUs=$ptsUs failed", e)
                                throw e
                            } finally {
                                if (!workTransferred) work?.release()
                                if (rotated != null && rotated !== raw) rotated.recycle()
                            }
                        }
                        drainPending()
                    } finally {
                        pending.forEach { it.bgrWork.release() }
                        segMasks.clear()
                        predictionWriter.close()
                    }

                    if (destroyed) return@Thread
                    if (segCount == 0 || clsCount == 0) {
                        throw VideoError.NoPredictionsProduced()
                    }
                    val predictions = PredictionCsvReader.read(predictionsFile)
                    if (predictions.seg.size != segCount || predictions.cls.size != clsCount) {
                        throw VideoError.PredictionCountMismatch(
                            segCount, predictions.seg.size,
                            clsCount, predictions.cls.size,
                        )
                    }
                    postAnalysisProgress(100)
                    AppLog.log(
                        "analysis done: decodedFrames=${decodeResult.decodedFrames} " +
                            "convertedFrames=${decodeResult.convertedFrames} " +
                            "decodeMs=${decodeResult.decodeMs} " +
                            "conversionMs=${decodeResult.conversionMs} " +
                            "seg=${predictions.seg.size} cls=${predictions.cls.size}"
                    )
                    sums["decode (MediaCodec sequential)"] = decodeResult.decodeMs.toDouble()
                    counts["decode (MediaCodec sequential)"] =
                        decodeResult.decodedFrames.toInt().coerceAtLeast(1)
                    sums["YUV->RGBA + scale"] = decodeResult.conversionMs.toDouble()
                    counts["YUV->RGBA + scale"] =
                        decodeResult.convertedFrames.toInt().coerceAtLeast(1)

                    val wallMs = (System.nanoTime() - wall0) / 1_000_000
                    val probabilities = predictions.cls.map { it.probability }
                    val meanCls = probabilities.average()
                    val summary = sums.entries.joinToString("\n") { (label, sum) ->
                        val count = counts[label]!!
                        "$label:  mean %.2f ms  (n=$count)".format(sum / count)
                    } + "\nfps=$fps decoded=${decodeResult.decodedFrames} " +
                        "converted=${decodeResult.convertedFrames} " +
                        "cls=${predictions.cls.size} (step=$step, expected=$nFrames) " +
                        "seg=${predictions.seg.size} (segStep=$segStep, expected=$nSeg)" +
                        "\ncls prob: mean %.3f min %.3f max %.3f".format(
                            meanCls,
                            probabilities.minOrNull() ?: 0f,
                            probabilities.maxOrNull() ?: 0f,
                        ) +
                        "\npredictions CSV: %.1f KiB".format(predictionsFile.length() / 1024.0) +
                        "\nanalysis total: $wallMs ms" +
                        "\nlog: $logPath"
                    val result = VideoResult(
                        uri,
                        predictionsFile,
                        fps,
                        step,
                        segStep,
                        rotation,
                        playbackDecodeW,
                        playbackDecodeH,
                        playbackFrameW,
                        playbackFrameH,
                        playbackPadSide,
                        playbackXOffset,
                        playbackYOffset,
                        summary,
                        thresholdSel,
                    )
                    AppLog.log("summary: " + playbackSummary(result, predictions).replace("\n", " | "))
                    runOnUiThread {
                        if (!destroyed) {
                            lastResult = result
                            startPlayback(result)
                        }
                    }
                } finally {
                    meta.release()
                }
            } catch (e: OutOfMemoryError) {
                if (destroyed) return@Thread
                lastResult = null
                clearAnnotationCache()
                AppLog.error("processVideo OOM after ${elapsedS()}s", e)
                val oomError = if (oomNTotal > 0) {
                    VideoError.OutOfMemoryDuringAnalysis(
                        oomDurationSec, oomNTotal, oomSegStep, oomClsStep
                    )
                } else {
                    VideoError.AnalysisFailed(e)
                }
                runOnUiThread {
                    if (!destroyed) {
                        stopPlayback()
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                        txtResult.text = oomError.message ?: "Out of memory"
                    }
                }
            } catch (e: VideoError) {
                if (destroyed) return@Thread
                lastResult = null
                clearAnnotationCache()
                AppLog.error("processVideo failed after ${elapsedS()}s", e)
                runOnUiThread {
                    if (!destroyed) {
                        stopPlayback()
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                        txtResult.text = e.message ?: "Unknown error"
                    }
                }
            } catch (e: Throwable) {
                if (destroyed) return@Thread
                lastResult = null
                clearAnnotationCache()
                AppLog.error("processVideo failed after ${elapsedS()}s", e)
                runOnUiThread {
                    if (!destroyed) {
                        stopPlayback()
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                        txtResult.text = "Error: ${e.javaClass.simpleName}: ${e.message}\n" +
                            "If this persists, try lower fps settings or a shorter video."
                    }
                }
            } finally {
                if (analysisThread === Thread.currentThread()) analysisThread = null
            }
        }
        analysisThread = worker
        worker.start()
    }

    private fun clearAnnotationCache() {
        val dir = annotationDir ?: return
        annotationDir = null
        if (!dir.deleteRecursively() && dir.exists()) {
            AppLog.error("could not delete prediction cache: ${dir.absolutePath}")
        }
    }

    private fun playbackSummary(res: VideoResult, predictions: PredictionSet): String {
        val informative = predictions.cls.count {
            it.probability >= res.threshold && it.ellipse != null && it.crop != null
        }
        val total = predictions.cls.size
        val playback = (
            "\nplayback: ${PLAYBACK_SIZE}px square  |  threshold: %.2f  |  " +
                "informative: %d/%d (%.0f%%)"
            ).format(
                res.threshold,
                informative,
                total,
                100.0 * informative / total.coerceAtLeast(1),
            )
        return res.summary + playback
    }

    private fun restartWithThreshold() {
        val current = lastResult ?: return
        val threshold = (spinThreshold.selectedItem as? String)?.toFloatOrNull() ?: return
        if (current.threshold == threshold) return
        val updated = current.copy(threshold = threshold)
        lastResult = updated
        AppLog.log("reusing predictions CSV with threshold=$threshold segRerun=false clsRerun=false")
        startPlayback(updated)
    }

    private fun stopPlayback() {
        playbackGeneration++
        playbackCancelled = true
        playing = false
        playbackThread?.interrupt()
        playbackThread = null
        synchronized(playbackLock) {
            playbackRenderer?.release()
            playbackRenderer = null
        }
        val oldDisplay = playbackDisplayBitmap
        playbackDisplayCanvas?.setBitmap(null)
        playbackDisplayCanvas = null
        playbackDisplayBitmap = null
        val oldCrop = currentCrop
        val oldInfo = currentInfo
        currentCrop = null
        currentInfo = null
        if (::imgVideoOrig.isInitialized) {
            imgVideoOrig.setImageDrawable(null)
            imgVideoCrop.setImageDrawable(null)
            imgVideoInfo.setImageDrawable(null)
        }
        oldDisplay?.recycle()
        oldCrop?.recycle()
        if (oldInfo != null && oldInfo !== oldCrop) oldInfo.recycle()
    }

    private fun startPlayback(res: VideoResult) {
        analysisProgress.visibility = View.GONE
        stopPlayback()
        val generation = playbackGeneration
        playbackCancelled = false
        playing = true
        setBusy(true)
        txtResult.setText(R.string.playing_video)
        txtTimings.text = res.summary
        val renderer = try {
            PlaybackFrameRenderer(
                res.frameW,
                res.frameH,
                res.padSide,
                res.xOffset,
                res.yOffset,
                PLAYBACK_SIZE,
                ContextCompat.getColor(this, R.color.mask_green),
            )
        } catch (e: Throwable) {
            playbackFailed(e)
            return
        }
        val display = try {
            Bitmap.createBitmap(PLAYBACK_SIZE, PLAYBACK_SIZE, Bitmap.Config.ARGB_8888)
        } catch (e: Throwable) {
            renderer.release()
            playbackFailed(e)
            return
        }
        playbackDisplayBitmap = display
        playbackDisplayCanvas = Canvas(display)
        synchronized(playbackLock) {
            playbackRenderer = renderer
        }

        val worker = Thread {
            try {
                val predictions = PredictionCsvReader.read(res.predictionsFile)
                if (predictions.seg.isEmpty() || predictions.cls.isEmpty()) {
                    throw VideoError.InvalidPredictionsFile("predictions file is empty")
                }
                val clsByIndex = predictions.cls.associateBy { it.frameIndex }
                runOnUiThread {
                    if (isPlaybackActive(generation)) {
                        txtTimings.text = playbackSummary(res, predictions)
                    }
                }

                var segPointer = 0
                var playbackStartNs = 0L
                val periodNs = (1_000_000_000L / res.fps).toLong().coerceAtLeast(1L)
                AppLog.optimization(
                    "playback pacing: sleep + busy-wait last 1ms (period=${periodNs / 1_000_000}ms @ ${res.fps}fps)"
                )
                SequentialVideoDecoder(this, res.uri).decode(
                    res.decodeW,
                    res.decodeH,
                    frameFilter = { _, _ -> true },
                    shouldCancel = { !isPlaybackActive(generation) },
                ) { raw, _, idx ->
                    if (playbackStartNs == 0L) playbackStartNs = System.nanoTime()
                    val targetNs = playbackStartNs + idx * periodNs
                    val remainingNs = targetNs - System.nanoTime()
                    if (remainingNs > 0L) {
                        // Sleep most of the remaining time, then busy-wait the last ~1ms
                        // for tighter frame pacing than Thread.sleep alone provides.
                        val sleepMs = (remainingNs / 1_000_000L) - 1L
                        if (sleepMs > 0L) {
                            Thread.sleep(sleepMs)
                        }
                        while (System.nanoTime() < targetNs) {
                            Thread.yield()
                        }
                    }
                    val rotated = orient(raw, res.rotation)
                    try {
                        while (
                            segPointer + 1 < predictions.seg.size &&
                            predictions.seg[segPointer + 1].frameIndex <= idx
                        ) {
                            segPointer++
                        }
                        val left = predictions.seg[segPointer]
                        val right = predictions.seg[
                            (segPointer + 1).coerceAtMost(predictions.seg.lastIndex)
                        ]
                        val fraction = if (right.frameIndex == left.frameIndex) {
                            0f
                        } else {
                            ((idx - left.frameIndex).toFloat() /
                                (right.frameIndex - left.frameIndex)).coerceIn(0f, 1f)
                        }
                        val cls = if (idx % res.step == 0L) clsByIndex[idx] else null
                        val frame = synchronized(playbackLock) {
                            if (isPlaybackActive(generation)) {
                                renderer.render(
                                    rotated,
                                    left.ellipse,
                                    right.ellipse,
                                    fraction,
                                    cls,
                                )
                            } else {
                                null
                            }
                        }
                        if (frame != null) {
                            runOnUiThread {
                                if (isPlaybackActive(generation)) {
                                    showPlaybackFrame(frame, cls, res.threshold)
                                } else {
                                    frame.crop?.recycle()
                                }
                            }
                        }
                    } finally {
                        if (rotated !== raw) rotated.recycle()
                    }
                }
                synchronized(playbackLock) {
                    if (playbackRenderer === renderer) {
                        renderer.release()
                        playbackRenderer = null
                    }
                }
                runOnUiThread {
                    if (isPlaybackActive(generation)) finishPlayback(generation)
                }
            } catch (e: Throwable) {
                synchronized(playbackLock) {
                    if (playbackRenderer === renderer) {
                        renderer.release()
                        playbackRenderer = null
                    }
                }
                if (isPlaybackActive(generation)) {
                    runOnUiThread {
                        if (isPlaybackActive(generation)) playbackFailed(e)
                    }
                }
            }
        }
        playbackThread = worker
        worker.start()
    }

    private fun isPlaybackActive(generation: Long): Boolean =
        playing && !destroyed && !playbackCancelled && playbackGeneration == generation

    private fun showPlaybackFrame(
        frame: PlaybackFrame,
        cls: ClsPrediction?,
        threshold: Float,
    ) {
        val display = playbackDisplayBitmap
        val displayCanvas = playbackDisplayCanvas
        if (display == null || displayCanvas == null) {
            frame.crop?.recycle()
            return
        }
        synchronized(playbackLock) {
            displayCanvas.drawBitmap(frame.original, 0f, 0f, null)
        }
        imgVideoOrig.setImageBitmap(display)
        val newCrop = frame.crop ?: return
        val oldCrop = currentCrop
        val oldInfo = currentInfo
        currentCrop = newCrop
        imgVideoCrop.setImageBitmap(newCrop)
        if (cls != null && cls.probability >= threshold && cls.ellipse != null && cls.crop != null) {
            currentInfo = newCrop
            imgVideoInfo.setImageBitmap(newCrop)
        }
        if (oldCrop != null && oldCrop !== currentCrop && oldCrop !== currentInfo) {
            oldCrop.recycle()
        }
        if (
            oldInfo != null && oldInfo !== oldCrop && oldInfo !== currentCrop &&
            oldInfo !== currentInfo
        ) {
            oldInfo.recycle()
        }
    }

    private fun finishPlayback(generation: Long) {
        if (generation != playbackGeneration) return
        playing = false
        playbackThread = null
        setBusy(false)
        txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
        txtResult.setText(R.string.replay_hint)
    }

    private fun playbackFailed(error: Throwable) {
        AppLog.error("playback failed", error)
        stopPlayback()
        setBusy(false)
        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
        val message = if (error is VideoError) {
            error.message ?: "Unknown playback error"
        } else {
            getString(R.string.playback_error, error.javaClass.simpleName, error.message)
        }
        txtResult.text = message
    }

    private fun setBusy(busy: Boolean) {
        val hasResult = lastResult != null
        if (!busy) analysisProgress.visibility = View.GONE
        progress.visibility =
            if (busy && analysisProgress.visibility != View.VISIBLE) View.VISIBLE else View.GONE
        btnPickVideo.isEnabled = !busy
        btnReplay.isEnabled = !busy && hasResult
        spinSegFps.isEnabled = PlaybackPolicy.processingFpsEnabled(busy, hasResult)
        spinClsFps.isEnabled = PlaybackPolicy.processingFpsEnabled(busy, hasResult)
        spinThreshold.isEnabled = PlaybackPolicy.thresholdEnabled(busy, hasResult)
    }

    /**
     * Calculates the maximum number of cls-only frames that can be pending
     * between two consecutive seg frames. These frames hold BGR mats in memory
     * while waiting for the next seg mask.
     *
     * Invariant: segStep >= clsStep (enforced by seg FPS <= cls FPS slider coupling).
     * This means seg frames are less frequent than cls frames, and cls-only frames
     * queue up between seg frames waiting for the next mask.
     *
     * With segStep=6, clsStep=2: frames at idx%6==0 are seg+cls, idx%2==0 are cls.
     * Between seg frames (6 apart), cls-only frames are at +2, +4 → 2 pending max.
     *
     * Maximum possible with spinner options (seg=1fps, cls=30fps on 30fps video):
     * segStep=30, clsStep=1 → 29 pending frames (~1.4 MiB).
     */
    private fun calculateMaxPending(segStep: Int, clsStep: Int): Int {
        // Invariant: segStep >= clsStep (seg FPS <= cls FPS).
        // If this is violated, the slider coupling or validation failed.
        if (segStep < clsStep) {
            AppLog.error("calculateMaxPending: segStep=$segStep < clsStep=$clsStep — invariant violated!")
        }
        if (segStep <= clsStep) return 0  // every cls frame is also a seg frame
        var maxPending = 0
        var currentPending = 0
        for (i in 1 until segStep) {
            if (i % clsStep == 0) {
                currentPending++
                if (currentPending > maxPending) maxPending = currentPending
            }
        }
        return maxPending
    }

    companion object {
        const val EXTRA_VIDEO_URI = "com.example.drretina.extra.VIDEO_URI"
        const val MODEL_INPUT = 128
        const val PLAYBACK_SIZE = 512
        const val DEFAULT_SEG_FPS_INDEX = 3
        const val DEFAULT_CLS_FPS_INDEX = 5
        const val DEFAULT_THRESHOLD_INDEX = 9

        /** Soft warning threshold — videos beyond this get a heads-up but still process. */
        const val WARN_DURATION_SEC = 120  // 2 minutes
        const val WARN_FRAMES = 3600       // 2 minutes at 30fps

        /**
         * Maximum allowed difference between MediaMetadataRetriever FPS and
         * MediaExtractor track FPS. Accounts for rounding differences in how
         * the two APIs report fractional frame rates (e.g., 29.97 vs 30.0).
         * A larger mismatch is logged as a fallback warning but does not fail.
         */
        const val FPS_CROSSCHECK_TOLERANCE = 0.5f

        /**
         * Default frame rate when neither metadata nor track FPS is available.
         * Matches the server convention in informative_frames/extract_inf_frames.py:210
         * which falls back to 30.0 with a warning when OpenCV reports invalid FPS.
         */
        const val DEFAULT_FPS = 30f

        /**
         * Hard limit on pending cls frames waiting for a seg mask.
         * Each pending frame holds a 128×128×3 BGR mat (~48 KiB).
         * 64 frames × 48 KiB ≈ 3 MiB — well within safe limits.
         * Exceeding this means seg FPS is too low relative to cls FPS.
         */
        const val MAX_PENDING_FRAMES = 64
    }
}

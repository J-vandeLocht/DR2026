package com.example.drretina

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.view.Surface
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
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
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * Single-video page (whole video; every FRAME_STEP-th frame is processed, playback in
 * real time at the original fps by holding each processed frame for FRAME_STEP ticks):
 *   top card    : original video + interpolated seg mask overlay (original fps)
 *   middle card : LENS-cropped video (ellipse lens crop per processed frame)
 *   bottom card : informative-only clip (lens crops with cls prob >= 0.5)
 *
 * Frames come from ONE sequential hardware decode pass (MediaExtractor + MediaCodec ->
 * Surface(SurfaceTexture) -> PixelCopy into a Bitmap): no random-access seeks, and no
 * manual Image/native-buffer reads (that path SIGSEGV'd on the S23). Seg runs on the
 * frame of each whole second; every step-th frame gets the lens crop + cls.
 *
 * Rotation: portrait phone videos are coded landscape with METADATA_KEY_VIDEO_ROTATION
 * = 90; we apply it COUNTER-CLOCKWISE (90 deg CCW on the S23) with Matrix.postRotate
 * so the video shows upright and the seg model sees upright frames.
 *
 * Between seconds the per-second prob masks are interpolated linearly per frame:
 * m(t) = (1-a)*p_k + a*p_{k+1}, and the lens crop of every processed frame is taken
 * from that interpolated mask (thr 0.5 -> largest CC -> fitEllipse -> square crop,
 * same as the frame page). Per-second work-res masks are stored at half resolution
 * to bound memory on long videos.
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

    private val handler = Handler(Looper.getMainLooper())
    private var playRunnable: Runnable? = null
    private var playing = false
    private var lastResult: VideoResult? = null

    /** Everything needed to replay the processed video without re-running the models. */
    private data class VideoResult(
        val origDisp: List<Bitmap>,      // display-res original frames (processed ones)
        val probDisp: List<FloatArray>,  // per-second prob masks at display res (for the overlay)
        val lensCrops: List<Bitmap>,     // CROP_DISP x CROP_DISP lens crop per processed frame
        val infoIdx: List<Int>,          // indices of informative frames (cls >= 0.5)
        val fps: Float,
        val step: Int,                   // processed every step-th frame; playback holds each
                                         // processed frame for step ticks (real-time speed)
        val summary: String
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

        btnPickVideo.setOnClickListener { pickVideo.launch("video/*") }
        btnReplay.isEnabled = false
        btnReplay.setOnClickListener {
            val r = lastResult
            if (r != null && !playing) playVideo(r)
        }

        try {
            pipeline = Pipeline(this)
            pipeline.loadModels()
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
        super.onDestroy()
    }

    // ---------------------------------------------------------------- video processing

    private fun acc(label: String, sums: MutableMap<String, Long>, counts: MutableMap<String, Int>, t0nano: Long) {
        sums[label] = (sums[label] ?: 0L) + (System.nanoTime() - t0nano) / 1_000_000
        counts[label] = (counts[label] ?: 0) + 1
    }

    /** Apply METADATA_KEY_VIDEO_ROTATION counter-clockwise: portrait S23 videos are coded
     *  landscape with KEY_ROTATION = 90, and they need 90 deg CCW (postRotate(270)) to be
     *  upright. postRotate takes clockwise degrees, so negate the metadata value. */
    private fun rotateIfNeeded(b: Bitmap, rotation: Int): Bitmap {
        if (rotation == 0) return b
        val m = Matrix()
        m.postRotate(((360 - rotation) % 360).toFloat())
        return Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true)
    }

    // ---------------------------------------------------------------- frame sources

    /** Ordered frame source: [nextFrame] returns the next frame (coded orientation), or null
     *  when the frame was skipped ([wanted] = false) or the stream ended ([eof]). */
    private interface FrameSource {
        val eof: Boolean
        fun nextFrame(wanted: Boolean): Bitmap?
        fun close()
    }

    /** android.graphics.PixelCopy invoked via REFLECTION: the class is API 24+, and a direct
     *  reference only compiles when the project's compileSdk >= 24 -- otherwise the build fails
     *  with "Unresolved reference 'PixelCopy'". Reflection compiles against any android.jar and
     *  calls the real PixelCopy at runtime on API 24+ devices. */
    private object PixelCopyCompat {
        private val cls = Class.forName("android.graphics.PixelCopy")
        private val listenerCls = Class.forName("android.graphics.PixelCopy\$OnPixelCopyFinishedListener")
        private val request = cls.getMethod("request",
            Surface::class.java, Bitmap::class.java, listenerCls, Handler::class.java)
        val SUCCESS: Int = cls.getField("SUCCESS").getInt(null)

        fun request(source: Surface, dest: Bitmap, handler: Handler, onDone: (Int) -> Unit) {
            val listener = java.lang.reflect.Proxy.newProxyInstance(
                listenerCls.classLoader, arrayOf(listenerCls)
            ) { _, _, args -> onDone((args?.get(0) as? Int) ?: -1); null }
            request.invoke(null, source, dest, listener, handler)
        }
    }

    /** Sequential hardware decode: MediaExtractor + MediaCodec -> Surface(SurfaceTexture) ->
     *  PixelCopy into a Bitmap. One front-to-back pass, no random-access seeks. Image planes
     *  are never touched (that path SIGSEGV'd on the S23); PixelCopy does the copy inside
     *  the framework. */
    private inner class CodecFrameSource(uri: Uri) : FrameSource {
        private val extractor = MediaExtractor()
        private val st = SurfaceTexture(0) // offscreen; only used as a Surface for the codec
        private val surface = Surface(st)
        private val pcThread = HandlerThread("pixelcopy").apply { start() }
        private val pcHandler = Handler(pcThread.looper)
        private val info = MediaCodec.BufferInfo()
        private val codec: MediaCodec
        private val codedW: Int
        private val codedH: Int
        private var sawInputEos = false
        private var idleAfterInputEos = 0
        override var eof = false
            private set

        init {
            // PixelCopy (called via reflection) needs API 24+ at runtime
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
                throw IllegalStateException("CodecFrameSource needs API 24+ (PixelCopy), device has ${Build.VERSION.SDK_INT}")
            }
            val afd = contentResolver.openAssetFileDescriptor(uri, "r")
                ?: throw IllegalStateException("cannot open $uri")
            try {
                extractor.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
                var fmt: MediaFormat? = null
                for (i in 0 until extractor.trackCount) {
                    val f = extractor.getTrackFormat(i)
                    val m = f.getString(MediaFormat.KEY_MIME)
                    if (m != null && m.startsWith("video/")) { fmt = f; extractor.selectTrack(i); break }
                }
                if (fmt == null) throw IllegalStateException("no video track in $uri")
                codedW = fmt.getInteger(MediaFormat.KEY_WIDTH)
                codedH = fmt.getInteger(MediaFormat.KEY_HEIGHT)
                st.setDefaultBufferSize(codedW, codedH)
                val c = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
                c.configure(fmt, surface, null, 0)
                c.start()
                codec = c
            } finally {
                afd.close()
            }
        }

        override fun nextFrame(wanted: Boolean): Bitmap? {
            if (eof) return null
            var idle = 0
            while (true) {
                // feed input INSIDE the loop: decoders often need several input buffers
                // before the first output frame -- feeding only once per call deadlocks
                if (!sawInputEos) {
                    val inIdx = codec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = codec.getInputBuffer(inIdx)!!
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            sawInputEos = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIdx = codec.dequeueOutputBuffer(info, 10_000)
                if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    // hard stall guard (~10 s without any output): never hang forever
                    if (++idle > 1000 || (sawInputEos && ++idleAfterInputEos > 500)) { eof = true; return null }
                    continue
                }
                idle = 0
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) continue
                if (outIdx < 0) continue
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) eof = true
                if (!wanted || info.size == 0) {
                    codec.releaseOutputBuffer(outIdx, false) // discard: never enters the surface queue
                    return null
                }
                codec.releaseOutputBuffer(outIdx, true) // render into the surface, then copy out
                val bmp = Bitmap.createBitmap(codedW, codedH, Bitmap.Config.ARGB_8888)
                val latch = CountDownLatch(1)
                var result = -1
                PixelCopyCompat.request(surface, bmp, pcHandler) { r -> result = r; latch.countDown() }
                latch.await(2, TimeUnit.SECONDS)
                val ok = result == PixelCopyCompat.SUCCESS
                if (!ok) bmp.recycle()
                return if (ok) bmp else null
            }
        }

        override fun close() {
            try { codec.stop() } catch (_: Throwable) {}
            try { codec.release() } catch (_: Throwable) {}
            try { extractor.release() } catch (_: Throwable) {}
            try { surface.release() } catch (_: Throwable) {}
            try { st.release() } catch (_: Throwable) {}
            pcThread.quitSafely()
        }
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
                // Rotation: prefer the video track's KEY_ROTATION (read via MediaExtractor,
                // metadata only -- no frame decoding); fall back to the retriever's
                // METADATA_KEY_VIDEO_ROTATION. Some Samsung files only carry it in the track.
                var rotation = -1
                var cfw = 0
                var cfh = 0
                try {
                    val ext = MediaExtractor()
                    val afd = contentResolver.openAssetFileDescriptor(uri, "r")
                    if (afd != null) {
                        ext.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
                        for (i in 0 until ext.trackCount) {
                            val f = ext.getTrackFormat(i)
                            val m = f.getString(MediaFormat.KEY_MIME)
                            if (m != null && m.startsWith("video/")) {
                                if (f.containsKey(MediaFormat.KEY_ROTATION)) rotation = f.getInteger(MediaFormat.KEY_ROTATION)
                                if (f.containsKey(MediaFormat.KEY_WIDTH)) cfw = f.getInteger(MediaFormat.KEY_WIDTH)
                                if (f.containsKey(MediaFormat.KEY_HEIGHT)) cfh = f.getInteger(MediaFormat.KEY_HEIGHT)
                                break
                            }
                        }
                        ext.release()
                        afd.close()
                    }
                } catch (_: Exception) {}
                if (rotation < 0) {
                    rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                        ?.toIntOrNull() ?: 0
                }
                rotation = ((rotation % 360) + 360) % 360
                if (cfw <= 0 || cfh <= 0) { cfw = 1920; cfh = 1080 } // coded landscape fallback
                val fw = if (rotation == 90 || rotation == 270) cfh else cfw // display dims
                val fh = if (rotation == 90 || rotation == 270) cfw else cfh
                val workW = fw / 2
                val workH = fh / 2 // working resolution for masks/crops
                val halfW = workW / 2
                val halfH = workH / 2 // per-second masks stored at half res (memory bound)
                val dispW = DISP_W
                val dispH = (fh * dispW / fw.toDouble()).roundToInt()
                val nSec = ((durMs / 1000) + 1).toInt().coerceAtLeast(1) // whole video
                val nTotal = (nSec * fps).toInt().coerceAtLeast(1)
                // process every FRAME_STEP-th frame, but never more than MAX_FRAMES frames
                val step = maxOf(FRAME_STEP, (nTotal + MAX_FRAMES - 1) / MAX_FRAMES)
                val nFrames = (nTotal + step - 1) / step

                val sums = mutableMapOf<String, Long>()
                val counts = mutableMapOf<String, Int>()
                var frameErrors = 0

                // frame index -> second k for the once-per-second seg frames
                val segKAt = HashMap<Int, Int>()
                for (k in 0 until nSec) segKAt[(k * fps).roundToInt()] = k

                // single sequential decode pass -- the only frame source; if codec setup
                // fails, the outer catch shows the error on screen
                val src: FrameSource = CodecFrameSource(uri)

                // ---- one ordered pass: seg on each whole-second frame, lens crop + cls on every step-th ----
                val probHalf = ArrayList<FloatArray>() // per-second prob masks, halfH*halfW, in order of k
                val probDisp = ArrayList<FloatArray>() // per-second prob masks, dispH*dispW, for the overlay
                val origDisp = ArrayList<Bitmap>() // display-res original frames
                val lensCrops = ArrayList<Bitmap>() // CROP_DISP x CROP_DISP lens crops
                val clsProbs = ArrayList<Float>()
                val infoIdx = ArrayList<Int>()     // indices of informative frames (cls >= 0.5)
                var frameIndex = 0
                var procCount = 0
                var segCount = 0
                while (!src.eof) {
                    val fi = frameIndex
                    val isSeg = segKAt.containsKey(fi)
                    val isProc = fi % step == 0 && procCount < MAX_FRAMES
                    val wanted = isSeg || isProc
                    var t = System.nanoTime()
                    val raw = try { src.nextFrame(wanted) } catch (e: Throwable) { frameErrors++; null }
                    acc("extract frame", sums, counts, t)
                    if (wanted && raw != null) {
                        try {
                            val frame = rotateIfNeeded(raw, rotation)
                            if (isSeg) {
                                var ok = false
                                try {
                                    val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                                    val bgr = pipeline.bitmapToBgr(work)
                                    t = System.nanoTime()
                                    val frameProb = pipeline.segProbMat(bgr) // pad + ONNX + prob back at work res
                                    acc("seg @${pipeline.segSize} (pad+ONNX+resize)", sums, counts, t)
                                    t = System.nanoTime()
                                    val dpMat = Mat()
                                    Imgproc.resize(frameProb, dpMat, Size(dispW.toDouble(), dispH.toDouble()))
                                    val dp = FloatArray(dispH * dispW)
                                    dpMat.get(0, 0, dp)
                                    val halfMat = Mat()
                                    Imgproc.resize(frameProb, halfMat, Size(halfW.toDouble(), halfH.toDouble()))
                                    val pf = FloatArray(halfH * halfW)
                                    halfMat.get(0, 0, pf)
                                    dpMat.release(); halfMat.release(); frameProb.release(); bgr.release()
                                    probHalf.add(pf)
                                    probDisp.add(dp)
                                    acc("seg postproc->masks", sums, counts, t)
                                    ok = true
                                } catch (e: Throwable) { frameErrors++ }
                                if (!ok) { // keep the per-second arrays aligned even if seg failed
                                    probHalf.add(FloatArray(halfH * halfW))
                                    probDisp.add(FloatArray(dispH * dispW))
                                }
                                segCount++
                                runOnUiThread { txtResult.text = getString(R.string.processing_video, segCount, nSec) }
                            }
                            if (isProc) {
                                val tSec = fi / fps
                                origDisp.add(Bitmap.createScaledBitmap(frame, dispW, dispH, true))
                                val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                                val bgrWork = pipeline.bitmapToBgr(work)

                                // interpolate the per-second prob masks: m = (1-a)*p_k + a*p_{k+1}
                                t = System.nanoTime()
                                val interp = FloatArray(halfH * halfW)
                                if (probHalf.isNotEmpty()) {
                                    val k = tSec.toInt().coerceIn(0, probHalf.size - 1)
                                    val k1 = (k + 1).coerceIn(0, probHalf.size - 1)
                                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                                    val p0 = probHalf[k]; val p1 = probHalf[k1]
                                    for (j in interp.indices) interp[j] = (1 - a) * p0[j] + a * p1[j]
                                }
                                acc("mask interp", sums, counts, t)

                                // lens (ellipse) mask of the interpolated frame -> square lens crop
                                t = System.nanoTime()
                                val halfMat = Mat(halfH, halfW, CvType.CV_32FC1)
                                halfMat.put(0, 0, interp)
                                val probMat = Mat()
                                Imgproc.resize(halfMat, probMat, Size(workW.toDouble(), workH.toDouble()))
                                halfMat.release()
                                val mask = pipeline.ellipseMaskFromProb(probMat) // thr 0.5 -> largest CC -> fitEllipse
                                probMat.release()
                                acc("lens fit (CC+ellipse) per frame", sums, counts, t)
                                t = System.nanoTime()
                                val hasLens = Core.countNonZero(mask) > 0
                                val cropBgr = pipeline.cropFromMask(bgrWork, mask)
                                mask.release()
                                lensCrops.add(Bitmap.createScaledBitmap(pipeline.bgrToBitmap(cropBgr), CROP_DISP, CROP_DISP, true))
                                acc("lens crop per frame", sums, counts, t)

                                // no lens in this frame: black crop, prob 0 (never informative) -- same as
                                // the server pipeline, which leaves maskless frames at prob 0
                                t = System.nanoTime()
                                val p = if (hasLens) {
                                    val q = pipeline.clsProb(cropBgr) // CLAHE + ONNX @clsSize
                                    acc("cls @${pipeline.clsSize} (CLAHE+ONNX) per frame", sums, counts, t)
                                    q
                                } else 0f
                                cropBgr.release()
                                clsProbs.add(p)
                                if (p >= 0.5f) infoIdx.add(origDisp.size - 1)
                                procCount++
                            }
                            if (fi % 15 == 0) runOnUiThread { txtResult.text = getString(R.string.processing_video, fi + 1, nTotal) }
                        } catch (e: Throwable) { frameErrors++ } // one bad frame must not kill the video
                    } else if (wanted) frameErrors++
                    frameIndex++
                    if (segCount >= nSec && procCount >= nFrames) break // all needed frames seen
                }
                src.close()
                retriever.release()
                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                val meanCls = if (clsProbs.isNotEmpty()) clsProbs.average() else 0.0
                val summary = sums.entries.joinToString("\n") { (lbl, s) ->
                    "$lbl:  mean ${s / counts[lbl]!!} ms  (n=${counts[lbl]})"
                } + "\nfps=$fps  rotation=$rotation  processed=$procCount/$frameIndex (step=$step)  seconds=$segCount/$nSec  frameErrors=$frameErrors" +
                    "\ncls prob:  mean %.3f  min %.3f  max %.3f  | informative frames: %d/%d (%.0f%%)".format(
                        meanCls, clsProbs.minOrNull() ?: 0f, clsProbs.maxOrNull() ?: 0f,
                        infoIdx.size, clsProbs.size, 100.0 * infoIdx.size / clsProbs.size.coerceAtLeast(1)) +
                    "\nprocessing total:  $wallMs ms"
                val result = VideoResult(origDisp, probDisp, lensCrops, infoIdx, fps, step, summary)
                lastResult = result
                playVideo(result)
            } catch (e: Throwable) {
                // Throwable (not just Exception): an Error in this thread would otherwise
                // kill the whole process silently (app "returns to home screen")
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
     *  for `step` ticks, and the mask overlay morphs every tick between the per-second masks. */
    private fun playVideo(res: VideoResult) {
        val origDisp = res.origDisp
        if (origDisp.isEmpty()) return
        val nFrames = origDisp.size
        val step = res.step
        val nTicks = nFrames * step
        val probDisp = res.probDisp
        val nSec = probDisp.size.coerceAtLeast(1) // guard: no seg mask at all -> plain playback
        val fps = res.fps
        val dispW = origDisp[0].width
        val dispH = origDisp[0].height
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
            val runnable = object : Runnable {
                override fun run() {
                    val i = (tick / step).coerceAtMost(nFrames - 1) // held frame
                    val tSec = tick.toDouble() / fps                // real time for the overlay
                    val k = tSec.toInt().coerceAtMost(nSec - 1)
                    val k1 = (k + 1).coerceAtMost(nSec - 1)
                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                    if (probDisp.isEmpty()) {
                        imgVideoOrig.setImageBitmap(origDisp[i])
                    } else {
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
                    }
                    imgVideoCrop.setImageBitmap(res.lensCrops[i])
                    while (infoPtr < res.infoIdx.size && res.infoIdx[infoPtr] <= i) infoPtr++
                    if (infoPtr > 0) imgVideoInfo.setImageBitmap(res.lensCrops[res.infoIdx[infoPtr - 1]])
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
        const val FRAME_STEP = 2         // process every 2nd frame (15 fps at 30 fps native);
                                         // playback stays real-time by holding each frame
        const val MAX_FRAMES = 900       // safety cap on processed frame count (memory)
        const val DISP_W = 192           // display width for the three playback videos
        const val CROP_DISP = 128        // stored lens-crop size per frame
    }
}

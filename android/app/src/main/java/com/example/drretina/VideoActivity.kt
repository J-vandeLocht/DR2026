package com.example.drretina

import android.graphics.Bitmap
import android.graphics.PixelCopy
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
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
 * Single-video page (whole video, kept frames capped at MAX_FRAMES, original fps):
 *   top card    : original video + seg mask overlay (morphs every frame)
 *   middle card : LENS-cropped video (ellipse lens crop per frame, original fps)
 *   bottom card : informative-only clip (lens crops with cls prob >= 0.5, original fps)
 *
 * The mp4 is decoded ONCE, sequentially, with a hardware MediaCodec (single pass,
 * no per-frame seeking): MediaMetadataRetriever.getFrameAtTime(OPTION_CLOSEST) costs
 * ~320 ms/frame on the S23 because every call re-decodes from the previous keyframe
 * (measured: 77 % of total processing time). The codec renders into a SurfaceTexture
 * surface; each needed frame is grabbed with PixelCopy into a Bitmap (a pure native
 * copy -- reading Image plane buffers directly SIGSEGVs on the S23) and converted to
 * a BGR Mat via OpenCV Utils. KEY_ROTATION is applied so portrait videos (coded
 * landscape) come out upright.
 *
 * seg runs once per second; per frame the mask is blended BACKWARD between the
 * per-second prob masks m(t) = (1-a)*p_{k-1} + a*p_k (the next second's mask does not
 * exist yet during a single forward pass), then thr 0.5 -> largest CC -> fitEllipse
 * -> square lens crop -> cls. The playback overlay uses the same blend, so the crop
 * video and the overlay stay in sync.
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
        val origDisp: List<Bitmap>,      // display-res original frames
        val probDisp: List<FloatArray>,  // per-second prob masks at display res (for the overlay)
        val lensCrops: List<Bitmap>,     // CROP_DISP x CROP_DISP lens crop per kept frame
        val infoIdx: List<Int>,          // indices of informative frames (cls >= 0.5)
        val fps: Float,
        val step: Int,                   // kept every step-th decoded frame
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

    private fun processVideo(uri: Uri) {
        runOnUiThread {
            setBusy(true)
            txtResult.setTextColor(ContextCompat.getColor(this, R.color.teal_700))
            txtResult.setText(R.string.running)
            txtTimings.text = ""
        }
        Thread {
            val wall0 = System.nanoTime()
            var codec: MediaCodec? = null
            var extractor: MediaExtractor? = null
            var assetFd: android.content.res.AssetFileDescriptor? = null
            var videoSurface: Surface? = null
            var surfaceTexture: SurfaceTexture? = null
            var copyThread: HandlerThread? = null
            try {
                // metadata only (no frame extraction -- that is what was slow)
                val retriever = MediaMetadataRetriever()
                retriever.setDataSource(this, uri)
                val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                val fps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                    ?.toFloatOrNull()?.takeIf { it > 0f } ?: 30f
                retriever.release()

                val ext = MediaExtractor()
                extractor = ext
                // MediaExtractor has NO setDataSource(Context, Uri) overload (only
                // MediaMetadataRetriever has it) -> open the content URI ourselves
                val afd = contentResolver.openAssetFileDescriptor(uri, "r")
                    ?: throw IllegalStateException("cannot open $uri")
                assetFd = afd
                ext.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
                var track = -1
                var fmt0: MediaFormat? = null
                for (i in 0 until ext.trackCount) {
                    val f = ext.getTrackFormat(i)
                    val m = f.getString(MediaFormat.KEY_MIME)
                    if (m != null && m.startsWith("video/")) { track = i; fmt0 = f; break }
                }
                val format = fmt0 ?: throw IllegalStateException("no video track in file")
                ext.selectTrack(track)
                val mime = format.getString(MediaFormat.KEY_MIME)!!
                // coded dims + rotation. Portrait phone videos are usually coded LANDSCAPE
                // with KEY_ROTATION=90 -- ignoring it showed the video sideways and fed the
                // sideways frame to the seg model (worse masks).
                var cw = format.getInteger(MediaFormat.KEY_WIDTH)
                var ch = format.getInteger(MediaFormat.KEY_HEIGHT)
                var rotation = if (format.containsKey(MediaFormat.KEY_ROTATION)) format.getInteger(MediaFormat.KEY_ROTATION) else 0
                var fw = 0; var fh = 0      // DISPLAY dims (after rotation)
                var workW = 0; var workH = 0 // working resolution for masks/crops
                val dispW = DISP_W
                var dispH = 0
                fun applyDims() {
                    fw = if (rotation == 90 || rotation == 270) ch else cw
                    fh = if (rotation == 90 || rotation == 270) cw else ch
                    workW = fw / 2; workH = fh / 2
                    dispH = (fh * dispW / fw.toDouble()).roundToInt()
                }
                applyDims()

                val dec = MediaCodec.createDecoderByType(mime)
                codec = dec
                // Render into a SurfaceTexture surface; grab frames with PixelCopy into a
                // Bitmap (pure native copy). Reading ImageReader plane buffers directly
                // SIGSEGV'd on the S23 (Fatal signal 11 in imageToBgr).
                val st = SurfaceTexture(0)
                surfaceTexture = st
                st.setDefaultBufferSize(cw, ch)
                val surf = Surface(st)
                videoSurface = surf
                dec.configure(format, surf, null, 0)
                dec.start()
                val ht = HandlerThread("pixelcopy")
                ht.start()
                copyThread = ht
                val pcHandler = Handler(ht.looper)

                val nSec = ((durMs / 1000) + 1).toInt().coerceAtLeast(1) // whole video, no 30 s cap
                var nFrames = (nSec * fps).toInt()
                val step = if (nFrames > MAX_FRAMES) (nFrames + MAX_FRAMES - 1) / MAX_FRAMES else 1
                if (step > 1) nFrames = (nFrames + step - 1) / step

                val sums = mutableMapOf<String, Long>()
                val counts = mutableMapOf<String, Int>()

                // rolling work-res prob masks (only p_{k-1} and p_k are ever needed during
                // the single pass -- storing one per second would OOM on long videos)
                var probPrev: FloatArray? = null
                var probCurr: FloatArray? = null
                val probDisp = ArrayList<FloatArray>() // per second k: dispH*dispW, kept for overlay/replay
                val origDisp = ArrayList<Bitmap>()     // display-res original frames (kept ones)
                val lensCrops = ArrayList<Bitmap>()    // CROP_DISP x CROP_DISP lens crops (kept ones)
                val clsProbs = ArrayList<Float>()
                val infoIdx = ArrayList<Int>()         // indices of informative frames (cls >= 0.5)

                // ---- single forward decode pass ----
                val info = MediaCodec.BufferInfo()
                var inputDone = false
                var outputDone = false
                var decodedIdx = 0
                var nextSegK = 0
                var frameErrors = 0
                while (!outputDone) {
                    if (!inputDone) {
                        val inIdx = dec.dequeueInputBuffer(10_000)
                        if (inIdx >= 0) {
                            val buf = dec.getInputBuffer(inIdx)!!
                            val size = ext.readSampleData(buf, 0)
                            if (size < 0) {
                                dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                dec.queueInputBuffer(inIdx, 0, size, ext.sampleTime, 0)
                                ext.advance()
                            }
                        }
                    }
                    val outIdx = dec.dequeueOutputBuffer(info, 10_000)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {}
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val of = dec.outputFormat
                            if (of.containsKey(MediaFormat.KEY_WIDTH) && of.containsKey(MediaFormat.KEY_HEIGHT)) {
                                cw = of.getInteger(MediaFormat.KEY_WIDTH)
                                ch = of.getInteger(MediaFormat.KEY_HEIGHT)
                                if (of.containsKey(MediaFormat.KEY_ROTATION)) rotation = of.getInteger(MediaFormat.KEY_ROTATION)
                                st.setDefaultBufferSize(cw, ch)
                                applyDims()
                            }
                        }
                        outIdx >= 0 -> {
                            if (info.size > 0) {
                                val tSec = info.presentationTimeUs / 1_000_000.0
                                val k = tSec.toInt().coerceIn(0, nSec - 1)
                                val needSeg = k >= nextSegK && nextSegK < nSec
                                val keep = decodedIdx % step == 0 && origDisp.size < MAX_FRAMES
                                // render only the frames we actually use into the surface
                                dec.releaseOutputBuffer(outIdx, needSeg || keep)
                                if (needSeg || keep) {
                                  try {
                                    var t = System.nanoTime()
                                    // native-safe frame grab: Surface -> Bitmap via PixelCopy
                                    val bmp = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888)
                                    val latch = CountDownLatch(1)
                                    PixelCopy.request(surf, bmp, { latch.countDown() }, pcHandler)
                                    latch.await(5, TimeUnit.SECONDS)
                                    var bgrFull = pipeline.bitmapToBgr(bmp)
                                    bmp.recycle()
                                    if (rotation != 0) {
                                        val r = Mat()
                                        when (rotation) {
                                            90 -> Core.rotate(bgrFull, r, Core.ROTATE_90_CLOCKWISE)
                                            180 -> Core.rotate(bgrFull, r, Core.ROTATE_180)
                                            270 -> Core.rotate(bgrFull, r, Core.ROTATE_90_COUNTERCLOCKWISE)
                                        }
                                        bgrFull.release(); bgrFull = r
                                    }
                                    acc("decode frame + PixelCopy", sums, counts, t)

                                    val work = Mat()
                                    Imgproc.resize(bgrFull, work, Size(workW.toDouble(), workH.toDouble()))

                                    if (needSeg) {
                                        t = System.nanoTime()
                                        val frameProb = pipeline.segProbMat(work) // pad + ONNX + prob at work res
                                        acc("seg @${pipeline.segSize} (pad+ONNX+resize)", sums, counts, t)
                                        val pf = FloatArray(workH * workW)
                                        frameProb.get(0, 0, pf)
                                        t = System.nanoTime()
                                        val dpMat = Mat()
                                        Imgproc.resize(frameProb, dpMat, Size(dispW.toDouble(), dispH.toDouble()))
                                        val dp = FloatArray(dispH * dispW)
                                        dpMat.get(0, 0, dp)
                                        frameProb.release(); dpMat.release() // free native memory per second
                                        while (probDisp.size <= k) probDisp.add(dp.copyOf())
                                        probPrev = probCurr ?: pf
                                        probCurr = pf
                                        nextSegK = k + 1
                                        acc("seg postproc->masks", sums, counts, t)
                                        runOnUiThread { txtResult.text = getString(R.string.processing_video, k + 1, nSec) }
                                    }

                                    if (keep) {
                                        t = System.nanoTime()
                                        val disp = Mat()
                                        Imgproc.resize(bgrFull, disp, Size(dispW.toDouble(), dispH.toDouble()))
                                        origDisp.add(pipeline.bgrToBitmap(disp))
                                        disp.release()
                                        acc("scale to display", sums, counts, t)

                                        // backward-blended per-frame mask: m = (1-a)*p_{k-1} + a*p_k
                                        t = System.nanoTime()
                                        val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                                        val p1 = probCurr ?: FloatArray(workH * workW)
                                        val p0 = probPrev ?: p1
                                        val interp = FloatArray(workH * workW)
                                        for (j in interp.indices) interp[j] = (1 - a) * p0[j] + a * p1[j]
                                        acc("mask interp", sums, counts, t)

                                        t = System.nanoTime()
                                        val probMat = Mat(workH, workW, CvType.CV_32FC1)
                                        probMat.put(0, 0, interp)
                                        val mask = pipeline.ellipseMaskFromProb(probMat) // thr 0.5 -> largest CC -> fitEllipse
                                        probMat.release()
                                        acc("lens fit (CC+ellipse) per frame", sums, counts, t)

                                        t = System.nanoTime()
                                        val cropBgr = pipeline.cropFromMask(work, mask)
                                        mask.release()
                                        lensCrops.add(Bitmap.createScaledBitmap(pipeline.bgrToBitmap(cropBgr), CROP_DISP, CROP_DISP, true))
                                        acc("lens crop per frame", sums, counts, t)

                                        t = System.nanoTime()
                                        val p = pipeline.clsProb(cropBgr) // CLAHE + ONNX @clsSize
                                        cropBgr.release()
                                        acc("cls @${pipeline.clsSize} (CLAHE+ONNX) per frame", sums, counts, t)
                                        clsProbs.add(p)
                                        if (p >= 0.5f) infoIdx.add(origDisp.size - 1)
                                        if (origDisp.size % 30 == 0) {
                                            runOnUiThread { txtResult.text = getString(R.string.processing_video, origDisp.size, nFrames) }
                                        }
                                    }
                                    bgrFull.release(); work.release() // free the big per-frame Mats
                                  } catch (e: Throwable) { frameErrors++ } // one bad frame must not kill the pass
                                }
                                decodedIdx++
                            } else {
                                dec.releaseOutputBuffer(outIdx, false) // EOS / empty buffer: don't render
                            }
                            if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) outputDone = true
                        }
                    }
                }
                dec.stop(); dec.release(); codec = null
                ext.release(); extractor = null

                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                val nKept = origDisp.size
                val meanCls = if (clsProbs.isNotEmpty()) clsProbs.average() else 0.0
                val summary = sums.entries.joinToString("\n") { (lbl, s) ->
                    "$lbl:  mean ${s / counts[lbl]!!} ms  (n=${counts[lbl]})"
                } + "\nfps=$fps  decoded=$decodedIdx  kept=$nKept  seconds=$nSec  step=$step  frameErrors=$frameErrors" +
                    "\ncls prob:  mean %.3f  min %.3f  max %.3f  | informative frames: %d/%d (%.0f%%)".format(
                        meanCls, clsProbs.minOrNull() ?: 0f, clsProbs.maxOrNull() ?: 0f,
                        infoIdx.size, clsProbs.size, 100.0 * infoIdx.size / clsProbs.size.coerceAtLeast(1)) +
                    "\nprocessing total:  $wallMs ms"
                val result = VideoResult(origDisp, probDisp, lensCrops, infoIdx, fps, step, summary)
                lastResult = result
                playVideo(result)
            } catch (e: Throwable) {
                // Throwable (not just Exception): an OutOfMemoryError in this thread would
                // otherwise kill the whole process silently (app "returns to home screen")
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.javaClass.simpleName}: ${e.message}"
                }
            } finally {
                try { codec?.stop(); codec?.release() } catch (_: Exception) {}
                try { extractor?.release() } catch (_: Exception) {}
                try { assetFd?.close() } catch (_: Exception) {}
                try { videoSurface?.release() } catch (_: Exception) {}
                try { surfaceTexture?.release() } catch (_: Exception) {}
                try { copyThread?.quitSafely() } catch (_: Exception) {}
            }
        }.start()
    }

    // ---------------------------------------------------------------- playback (replayable)

    /** Play the three videos at the original fps; the mask overlay morphs between per-second masks. */
    private fun playVideo(res: VideoResult) {
        val origDisp = res.origDisp
        if (origDisp.isEmpty()) return
        val nFrames = origDisp.size
        val probDisp = res.probDisp
        val nSec = probDisp.size
        val fps = res.fps
        val step = res.step
        val delayMs = (1000L * step / fps).toLong().coerceAtLeast(1L)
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
                    val i = tick
                    val tSec = i * step / fps
                    val k = tSec.toInt().coerceIn(0, nSec - 1)
                    val km1 = (k - 1).coerceAtLeast(0) // same backward blend as the per-frame crops
                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                    val p0 = probDisp[km1]; val p1 = probDisp[k]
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
                    imgVideoCrop.setImageBitmap(res.lensCrops[i])
                    while (infoPtr < res.infoIdx.size && res.infoIdx[infoPtr] <= i) infoPtr++
                    if (infoPtr > 0) imgVideoInfo.setImageBitmap(res.lensCrops[res.infoIdx[infoPtr - 1]])
                    tick++
                    if (tick < nFrames) handler.postDelayed(this, delayMs)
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
        const val MAX_FRAMES = 900       // safety cap on kept frame count (memory); longer
                                         // videos are sub-sampled via step, not truncated
        const val DISP_W = 96            // display width for the three playback videos
        const val CROP_DISP = 96         // stored lens-crop size per frame
    }
}

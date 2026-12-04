package com.example.drretina

import android.graphics.Bitmap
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
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.roundToInt

/**
 * Single-video page (first MAX_VIDEO_SECONDS seconds, original fps):
 *   top card    : original video + interpolated seg mask overlay
 *   middle card : LENS-cropped video (ellipse lens crop per frame, original fps)
 *   bottom card : informative-only clip (lens crops with cls prob >= 0.5, original fps)
 *
 * seg runs once per second; between seconds the per-second prob masks are
 * interpolated linearly per frame: m(t) = (1-a)*mask_k + a*mask_{k+1}, and the
 * lens crop of every frame is taken from that interpolated mask
 * (thr 0.5 -> largest CC -> fitEllipse -> square crop, same as the frame page).
 *
 * The processed result is kept and can be replayed any number of times with
 * the Replay button.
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
        val lensCrops: List<Bitmap>,     // CROP_DISP x CROP_DISP lens crop per frame
        val infoIdx: List<Int>,          // indices of informative frames (cls >= 0.5)
        val fps: Float,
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
                val probWork = ArrayList<FloatArray>() // [nSec] workH*workW, prob in the working frame
                val probDisp = ArrayList<FloatArray>() // [nSec] dispH*dispW, for the overlay
                for (k in 0 until nSec) {
                    var t = System.nanoTime()
                    // OPTION_CLOSEST (not CLOSEST_SYNC): we want the actual frame at second k,
                    // not the nearest keyframe (keyframes are ~1 s apart on phone videos)
                    val frame = retriever.getFrameAtTime(k * 1_000_000L, MediaMetadataRetriever.OPTION_CLOSEST)
                    acc("sample seg frame (1/s)", sums, counts, t)
                    if (frame == null) {
                        probWork.add(FloatArray(workH * workW))
                        probDisp.add(FloatArray(dispH * dispW))
                        continue
                    }
                    val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                    val bgr = pipeline.bitmapToBgr(work)
                    t = System.nanoTime()
                    val frameProb = pipeline.segProbMat(bgr) // pad + ONNX + prob back at work res
                    acc("seg @${pipeline.segSize} (pad+ONNX+resize)", sums, counts, t)
                    val pf = FloatArray(workH * workW)
                    frameProb.get(0, 0, pf)
                    probWork.add(pf)
                    t = System.nanoTime()
                    val dpMat = Mat()
                    Imgproc.resize(frameProb, dpMat, Size(dispW.toDouble(), dispH.toDouble()))
                    val dp = FloatArray(dispH * dispW)
                    dpMat.get(0, 0, dp)
                    probDisp.add(dp)
                    acc("seg postproc->masks", sums, counts, t)
                    runOnUiThread { txtResult.text = getString(R.string.processing_video, k + 1, nSec) }
                }

                // ---- phase 2: every original frame -> interpolated LENS crop + cls ----
                val origDisp = ArrayList<Bitmap>() // display-res original frames
                val lensCrops = ArrayList<Bitmap>() // CROP_DISP x CROP_DISP lens crops
                val clsProbs = ArrayList<Float>()
                val infoIdx = ArrayList<Int>()     // indices of informative frames (cls >= 0.5)
                for (i in 0 until nFrames) {
                    val tSec = i * step / fps
                    var t = System.nanoTime()
                    // OPTION_CLOSEST: decode the true frame at tSec. CLOSEST_SYNC would return
                    // the nearest keyframe (~1/s), making the video itself run at ~1 fps
                    // while only the interpolated mask overlay moved at the original fps.
                    val frame = retriever.getFrameAtTime((tSec * 1_000_000).toLong(), MediaMetadataRetriever.OPTION_CLOSEST)
                    acc("extract frame", sums, counts, t)
                    if (frame == null) continue
                    origDisp.add(Bitmap.createScaledBitmap(frame, dispW, dispH, true))
                    val work = Bitmap.createScaledBitmap(frame, workW, workH, true)
                    val bgrWork = pipeline.bitmapToBgr(work)

                    // interpolate the per-second prob masks: m = (1-a)*p_k + a*p_{k+1}
                    t = System.nanoTime()
                    val k = tSec.toInt().coerceAtMost(nSec - 1)
                    val k1 = (k + 1).coerceAtMost(nSec - 1)
                    val a = (tSec - k).toFloat().coerceIn(0f, 1f)
                    val p0 = probWork[k]; val p1 = probWork[k1]
                    val interp = FloatArray(workH * workW)
                    for (j in interp.indices) interp[j] = (1 - a) * p0[j] + a * p1[j]
                    acc("mask interp", sums, counts, t)

                    // lens (ellipse) mask of the interpolated frame -> square lens crop
                    t = System.nanoTime()
                    val probMat = Mat(workH, workW, CvType.CV_32FC1)
                    probMat.put(0, 0, interp)
                    val mask = pipeline.ellipseMaskFromProb(probMat) // thr 0.5 -> largest CC -> fitEllipse
                    acc("lens fit (CC+ellipse) per frame", sums, counts, t)
                    t = System.nanoTime()
                    val cropBgr = pipeline.cropFromMask(bgrWork, mask)
                    lensCrops.add(Bitmap.createScaledBitmap(pipeline.bgrToBitmap(cropBgr), CROP_DISP, CROP_DISP, true))
                    acc("lens crop per frame", sums, counts, t)

                    t = System.nanoTime()
                    val p = pipeline.clsProb(cropBgr) // CLAHE + ONNX @clsSize
                    acc("cls @${pipeline.clsSize} (CLAHE+ONNX) per frame", sums, counts, t)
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
                val result = VideoResult(origDisp, probDisp, lensCrops, infoIdx, fps, summary)
                lastResult = result
                playVideo(result)
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.message}"
                }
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
                    imgVideoCrop.setImageBitmap(res.lensCrops[i])
                    while (infoPtr < res.infoIdx.size && res.infoIdx[infoPtr] <= i) infoPtr++
                    if (infoPtr > 0) imgVideoInfo.setImageBitmap(res.lensCrops[res.infoIdx[infoPtr - 1]])
                    tick++
                    if (tick < nFrames) handler.postDelayed(this, (1000L / fps).toLong())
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
        const val MAX_VIDEO_SECONDS = 30 // only the first 30 s of a video are processed
        const val MAX_FRAMES = 1200      // safety cap on frame count (memory)
        const val DISP_W = 144           // display width for the three playback videos
        const val CROP_DISP = 128        // stored lens-crop size per frame
    }
}

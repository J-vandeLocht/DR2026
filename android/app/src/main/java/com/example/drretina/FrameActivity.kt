package com.example.drretina

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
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
import org.opencv.core.Mat

/**
 * Single-frame page: pick a photo -> seg (seg_fold_0.onnx) -> largest-CC + ellipse lens
 * mask -> square lens crop -> cls (cls_fold_0.onnx + CLAHE) -> informative probability.
 * All model/image code lives in [Pipeline]; this class only wires UI + timings.
 */
class FrameActivity : AppCompatActivity() {

    private lateinit var pipeline: Pipeline

    private lateinit var btnPick: Button
    private lateinit var progress: ProgressBar
    private lateinit var txtResult: TextView
    private lateinit var txtTimings: TextView
    private lateinit var imgOriginal: ImageView
    private lateinit var imgOverlay: ImageView
    private lateinit var imgCrop: ImageView

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) runPipeline(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_frame)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        btnPick = findViewById(R.id.btnPick)
        progress = findViewById(R.id.progressRunning)
        txtResult = findViewById(R.id.txtResult)
        txtTimings = findViewById(R.id.txtTimings)
        imgOriginal = findViewById(R.id.imgOriginal)
        imgOverlay = findViewById(R.id.imgOverlay)
        imgCrop = findViewById(R.id.imgCrop)
        btnPick.setOnClickListener { pickImage.launch("image/*") }

        try {
            pipeline = Pipeline(this)
            pipeline.loadModels(MODEL_INPUT)
            if (pipeline.modelOption == ModelOption.EARLY_ROI) {
                findViewById<TextView>(R.id.labelMask).setText(R.string.label_mask_direct)
                findViewById<TextView>(R.id.labelCrop).setText(R.string.label_crop_direct)
            }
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
    }

    override fun onDestroy() {
        if (::pipeline.isInitialized) pipeline.close()
        AppLog.close()
        super.onDestroy()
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
            val logPath = AppLog.start(this, "frame")
            AppLog.log("uri=$uri")
            try {
                val bitmap = timed("decode image", timings) {
                    BitmapFactory.decodeStream(contentResolver.openInputStream(uri))
                        ?: throw VideoError.AnalysisFailed(
                            IllegalStateException("could not decode image from $uri")
                        )
                }
                val frame = timed("bitmap->BGR Mat", timings) { pipeline.bitmapToBgr(bitmap) }
                if (pipeline.modelOption == ModelOption.EARLY_ROI) {
                    try {
                        runDirectPipeline(bitmap, frame, timings, wall0, logPath)
                    } finally {
                        frame.release()
                    }
                    return@Thread
                }

                // ---- seg stage: pad-to-square, ONNX @segSize, prob back at frame res ----
                val frameProb = timed("seg @${pipeline.segSize} (pad+ONNX+resize)", timings) {
                    pipeline.segProbMat(frame)
                }

                // ---- postproc: thr 0.5 -> largest CC -> fitEllipse = lens mask ----
                val mask = timed("thr 0.5 + largest CC + fitEllipse (lens)", timings) {
                    pipeline.ellipseMaskFromProb(frameProb)
                }
                if (Core.countNonZero(mask) == 0) {
                    runOnUiThread {
                        setBusy(false)
                        txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                        txtResult.setText(R.string.no_retina)
                    }
                    return@Thread
                }

                // ---- square lens crop around the mask bbox (black padding outside) ----
                val crop = timed("lens crop (mask + crop_and_pad)", timings) {
                    pipeline.cropFromMask(frame, mask)
                }

                // ---- cls stage: crop -> resize clsSize + CLAHE -> informative prob ----
                val clsProb = timed("cls @${pipeline.clsSize} (CLAHE + ONNX)", timings) {
                    pipeline.clsProb(crop)
                }

                val outBitmaps = timed("output bitmaps (crop + overlay)", timings) {
                    Pair(
                        pipeline.bgrToBitmap(crop),
                        pipeline.maskOverlay(bitmap, mask, ContextCompat.getColor(this, R.color.mask_green))
                    )
                }
                val wallMs = (System.nanoTime() - wall0) / 1_000_000
                runOnUiThread {
                    setBusy(false)
                    imgOriginal.setImageBitmap(bitmap)
                    imgOverlay.setImageBitmap(outBitmaps.second)
                    imgCrop.setImageBitmap(outBitmaps.first)
                    txtResult.text = "Informative frame: %.1f %%".format(clsProb * 100)
                    txtResult.setTextColor(
                        ContextCompat.getColor(this, if (clsProb >= 0.5f) R.color.good else R.color.bad)
                    )
                    txtTimings.text = timings.joinToString("\n") { "${it.first}:  ${it.second} ms" } +
                        "\ntotal:  $wallMs ms" +
                        "\nlog: $logPath"
                }
                AppLog.log("done in ${wallMs} ms, cls=$clsProb, timings=" +
                    timings.joinToString(", ") { "${it.first}=${it.second}ms" })
            } catch (e: VideoError) {
                AppLog.error("frame pipeline failed", e)
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = e.message ?: "Unknown error"
                }
            } catch (e: Exception) {
                AppLog.error("frame pipeline failed", e)
                runOnUiThread {
                    setBusy(false)
                    txtResult.setTextColor(ContextCompat.getColor(this, R.color.bad))
                    txtResult.text = "Error: ${e.javaClass.simpleName}: ${e.message}"
                }
            }
        }.start()
    }

    private fun runDirectPipeline(
        bitmap: Bitmap,
        frame: Mat,
        timings: MutableList<Pair<String, Long>>,
        wall0: Long,
        logPath: String,
    ) {
        val analysis = timed("early ROI @${pipeline.directSize} (pad+CLAHE+ONNX)", timings) {
            pipeline.directAnalyze(frame)
        }
        try {
            val probability = analysis.probability
            val outBitmaps = timed("output bitmaps (crop + ellipse overlay)", timings) {
                Pair(
                    pipeline.bgrToBitmap(analysis.crop),
                    pipeline.maskOverlay(
                        bitmap, analysis.mask, ContextCompat.getColor(this, R.color.mask_green)
                    ),
                )
            }
            val wallMs = (System.nanoTime() - wall0) / 1_000_000
            runOnUiThread {
                setBusy(false)
                imgOriginal.setImageBitmap(bitmap)
                imgOverlay.setImageBitmap(outBitmaps.second)
                imgCrop.setImageBitmap(outBitmaps.first)
                txtResult.text = "Informative frame: %.1f %%".format(probability * 100)
                txtResult.setTextColor(
                    ContextCompat.getColor(this, if (probability >= 0.5f) R.color.good else R.color.bad)
                )
                txtTimings.text = timings.joinToString("\n") { "${it.first}:  ${it.second} ms" } +
                    "\ntotal:  $wallMs ms" +
                    "\nlog: $logPath"
            }
            AppLog.log(
                "direct done in ${wallMs} ms, cls=$probability, " +
                    "ellipse=${analysis.ellipse}, timings=" +
                    timings.joinToString(", ") { "${it.first}=${it.second}ms" }
            )
        } finally {
            analysis.mask.release()
            analysis.crop.release()
        }
    }

    private fun setBusy(busy: Boolean) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnPick.isEnabled = !busy
    }

    private companion object {
        const val MODEL_INPUT = 128
    }
}

package com.example.drretina

import android.content.ActivityNotFoundException
import android.content.Intent
import android.os.Bundle
import android.os.Environment
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Spinner
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.core.content.FileProvider
import com.google.android.material.button.MaterialButton
import java.io.File

/**
 * Menu screen. Three pages:
 *   [Single frame]   -> FrameActivity  (pick a photo, seg + lens crop + cls once)
 *   [Single video]   -> VideoActivity  (pick an mp4, selectable seg/cls fps, replayable)
 *   [Capture video]  -> camera app, then VideoActivity for the recorded mp4
 */
class MainActivity : AppCompatActivity() {

    private lateinit var btnCaptureVideo: MaterialButton
    private var pendingCaptureFile: File? = null

    private val captureVideo =
        registerForActivityResult(ActivityResultContracts.CaptureVideo()) { success ->
            val file = pendingCaptureFile
            if (success && file != null && file.isFile && file.length() > 0L) {
                try {
                    val uri = FileProvider.getUriForFile(
                        this, "$packageName.fileprovider", file
                    )
                    startActivity(
                        Intent(this, VideoActivity::class.java)
                            .putExtra(VideoActivity.EXTRA_VIDEO_URI, uri.toString())
                            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    )
                    pendingCaptureFile = null
                    btnCaptureVideo.isEnabled = true
                } catch (_: Exception) {
                    pendingCaptureFile = null
                    btnCaptureVideo.isEnabled = true
                    Toast.makeText(
                        this, R.string.capture_failed, Toast.LENGTH_LONG
                    ).show()
                }
            } else {
                clearPendingCapture(R.string.capture_not_saved)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        pendingCaptureFile = savedInstanceState
            ?.getString(STATE_CAPTURE_FILE)
            ?.let(::File)
            ?.takeIf { it.exists() }
        // capture Java-level crashes/Errors on any thread into the run log (native
        // SIGSEGV still kills silently, but the last AppLog line then shows the step)
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            AppLog.error("UNCAUGHT in thread ${t.name}", e)
        }
        setContentView(R.layout.activity_main)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        val modelSpinner = findViewById<Spinner>(R.id.spinModel)
        val modelAdapter = ArrayAdapter.createFromResource(
            this, R.array.model_options, android.R.layout.simple_spinner_item
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        modelSpinner.adapter = modelAdapter
        modelSpinner.setSelection(ModelOption.load(this).ordinal)
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?, view: View?, position: Int, id: Long
            ) {
                ModelOption.save(this@MainActivity, ModelOption.fromIndex(position))
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        findViewById<MaterialButton>(R.id.btnFrame).setOnClickListener {
            startActivity(Intent(this, FrameActivity::class.java))
        }
        findViewById<MaterialButton>(R.id.btnVideo).setOnClickListener {
            startActivity(Intent(this, VideoActivity::class.java))
        }
        btnCaptureVideo = findViewById(R.id.btnCaptureVideo)
        btnCaptureVideo.isEnabled = pendingCaptureFile == null
        btnCaptureVideo.setOnClickListener { startCapture() }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        pendingCaptureFile?.let {
            outState.putString(STATE_CAPTURE_FILE, it.absolutePath)
        }
        super.onSaveInstanceState(outState)
    }

    private fun startCapture() {
        if (pendingCaptureFile != null) return
        val file = try {
            createCaptureFile()
        } catch (_: Exception) {
            Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
            return
        }
        pendingCaptureFile = file
        btnCaptureVideo.isEnabled = false
        try {
            val uri = FileProvider.getUriForFile(
                this, "$packageName.fileprovider", file
            )
            captureVideo.launch(uri)
        } catch (_: ActivityNotFoundException) {
            clearPendingCapture(R.string.capture_unavailable)
        } catch (_: Exception) {
            clearPendingCapture(R.string.capture_failed)
        }
    }

    private fun createCaptureFile(): File {
        val directory = getExternalFilesDir(Environment.DIRECTORY_MOVIES)
            ?: File(filesDir, "captures")
        if (!directory.isDirectory && !directory.mkdirs()) {
            throw IllegalStateException("Could not create ${directory.absolutePath}")
        }
        return File.createTempFile("capture_", ".mp4", directory)
    }

    private fun clearPendingCapture(messageRes: Int) {
        pendingCaptureFile?.delete()
        pendingCaptureFile = null
        btnCaptureVideo.isEnabled = true
        Toast.makeText(this, messageRes, Toast.LENGTH_LONG).show()
    }

    private companion object {
        const val STATE_CAPTURE_FILE = "pending_capture_file"
    }
}

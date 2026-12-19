package com.example.drretina

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.provider.MediaStore
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Minimal file logger so runs can be shared without Logcat: one timestamped file per run
 * in the public Downloads folder,
 *   Download/DRRetina/<run>_<timestamp>.log
 * (visible in the Files app under Downloads and over USB; written via MediaStore on
 * API 29+, so no storage permission is needed). On older Android or if MediaStore
 * fails, falls back to the app-specific external dir (visible over USB pre-Android 11).
 * All methods are safe to call before start() (they no-op) and from any thread.
 */
object AppLog {
    private var out: OutputStream? = null
    private var displayPath: String = ""
    private val timeFmt = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    private val dateFmt = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
    private var lastFlushMs = 0L

    /** Starts a new run log; returns the user-visible path of the file. */
    @Synchronized
    fun start(context: Context, runName: String): String {
        close()
        val stamp = dateFmt.format(Date())
        val name = "${runName}_$stamp.log"
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                val values = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                    put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/DRRetina/")
                }
                val uri = context.contentResolver.insert(
                    MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL), values
                )
                if (uri != null) {
                    out = context.contentResolver.openOutputStream(uri)
                    displayPath = "Download/DRRetina/$name"
                }
            } catch (_: Throwable) {
                out = null
            }
        }
        if (out == null) {
            val dir = File(context.getExternalFilesDir(null), "logs").apply { mkdirs() }
            val f = File(dir, name)
            f.createNewFile()
            out = f.outputStream()
            displayPath = f.absolutePath
        }
        write("=== $runName start ${Date()} ===")
        write("device: ${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT})")
        return displayPath
    }

    @Synchronized
    fun log(msg: String) {
        write(msg)
    }

    @Synchronized
    fun error(msg: String, t: Throwable? = null) {
        write("ERROR $msg" + (t?.let { "\n${it.stackTraceToString()}" } ?: ""))
    }

    @Synchronized
    fun currentPath(): String = displayPath

    @Synchronized
    fun close() {
        try {
            out?.flush()
            out?.close()
        } catch (_: Throwable) {
        }
        out = null
        lastFlushMs = 0L
    }

    private fun write(line: String) {
        try {
            val o = out ?: return
            val now = System.currentTimeMillis()
            o.write("${timeFmt.format(Date(now))}  $line\n".toByteArray())
            if (now - lastFlushMs >= 250L) {
                o.flush()
                lastFlushMs = now
            }
        } catch (_: Throwable) {
            // logging must never break the app
        }
    }
}

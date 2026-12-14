package com.example.drretina

import android.content.Context
import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Minimal file logger so runs can be shared without Logcat: one timestamped file per run
 * under getExternalFilesDir()/logs/, i.e.
 *   /storage/emulated/0/Android/data/com.example.drretina/files/logs/<run>_<timestamp>.log
 * (reachable over USB / file manager; no permissions needed for the app-specific dir).
 * All methods are safe to call before start() (they no-op) and from any thread.
 */
object AppLog {
    private var file: File? = null
    private val timeFmt = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    private val dateFmt = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

    @Synchronized
    fun start(context: Context, runName: String): File {
        val dir = File(context.getExternalFilesDir(null), "logs").apply { mkdirs() }
        val f = File(dir, "${runName}_${dateFmt.format(Date())}.log")
        file = f
        write("=== $runName start ${Date()} ===")
        write("device: ${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT}, ${Build.FINGERPRINT.take(60)})")
        return f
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
    fun currentFile(): File? = file

    private fun write(line: String) {
        val f = file ?: return
        try {
            f.appendText("${timeFmt.format(Date())}  $line\n")
        } catch (_: Throwable) {
            // logging must never break the app
        }
    }
}

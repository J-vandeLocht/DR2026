package com.example.drretina

import android.content.Context
import android.os.Build
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Minimal file logger for debugging. Logs are written to the app-specific external
 * files directory (Android/data/com.example.drretina/files/logs/), NOT to public
 * storage. This is a medical app — run logs may contain sensitive patient data and
 * must not be world-readable.
 *
 * Users can retrieve logs via: adb pull /sdcard/Android/data/com.example.drretina/files/logs/
 * or through Android Studio's Device File Explorer.
 *
 * Log categories:
 *   INFO        — general progress and state information
 *   FALLBACK    — a fallback code path was used (not silent, explicitly logged)
 *   OPTIMIZATION— an optimization was applied or a fast path was taken
 *   ERROR       — something went wrong
 *
 * All methods are safe to call before start() (they no-op) and from any thread.
 */
object AppLog {
    private var out: OutputStream? = null
    private var displayPath: String = ""
    private val timeFmt = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    private val dateFmt = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
    private var lastFlushMs = 0L

    /** Starts a new run log; returns the file path for display. */
    @Synchronized
    fun start(context: Context, runName: String): String {
        close()
        val stamp = dateFmt.format(Date())
        val name = "${runName}_$stamp.log"
        val dir = File(context.getExternalFilesDir(null), "logs").apply { mkdirs() }
        val f = File(dir, name)
        f.createNewFile()
        out = f.outputStream()
        displayPath = f.absolutePath
        writeRaw("=== $runName start ${Date()} ===")
        writeRaw("device: ${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT})")
        writeRaw("abi: ${Build.SUPPORTED_ABIS.joinToString()}")
        writeRaw("hardware: ${Build.HARDWARE}")
        return displayPath
    }

    @Synchronized
    fun log(msg: String) {
        write("INFO", msg)
    }

    /** Logs a fallback — a non-primary code path was taken. Always visible in logs. */
    @Synchronized
    fun fallback(msg: String) {
        write("FALLBACK", msg)
    }

    /** Logs an optimization — a fast path was taken or an optimization is active. */
    @Synchronized
    fun optimization(msg: String) {
        write("OPTIMIZATION", msg)
    }

    @Synchronized
    fun error(msg: String, t: Throwable? = null) {
        write("ERROR", msg + (t?.let { "\n${it.stackTraceToString()}" } ?: ""))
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

    private fun write(category: String, line: String) {
        writeRaw("[$category] $line")
    }

    private fun writeRaw(line: String) {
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

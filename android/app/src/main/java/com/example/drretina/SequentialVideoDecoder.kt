package com.example.drretina

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Sequential MediaExtractor + MediaCodec decoder. Filtering happens before YUV conversion,
 * so skipped frames still use the hardware decoder but do not allocate Bitmaps or enter OpenCV.
 * The callback receives a decoder-owned Bitmap that is recycled when the callback returns.
 *
 * YUV format support (all paths are explicitly logged — no silent fallbacks):
 *   - NV12 / NV21 (semi-planar, pixelStride=2): fast path via cvtColorTwoPlane
 *   - I420 / YV12 (fully planar, pixelStride=1): compatibility path via plane copy +
 *     cvtColor — used by many older devices and some hardware decoders
 *
 * Fail-fast policy: unsupported formats, invalid dimensions, or timing anomalies
 * raise a [VideoError] immediately. Supported fallbacks (e.g. I420) are logged.
 */
class SequentialVideoDecoder(
    private val context: Context,
    private val uri: Uri,
) {

    data class VideoInfo(
        val mime: String,
        val width: Int,
        val height: Int,
        val durationUs: Long,
        val frameRate: Float,
    )

    data class DecodeResult(
        val decodedFrames: Long,
        val convertedFrames: Long,
        val decodeMs: Long,
        val conversionMs: Long,
    )

    companion object {
        private const val TIMEOUT_US = 10_000L

        /**
         * VFR detection ignores two startup deltas, estimates the baseline from
         * the median of the next five, and rejects only after three outliers.
         * Outliers are deltas below 0.5× or above 1.5× the baseline. This tolerates
         * isolated encoder timestamp jitter while detecting sustained rate changes.
         */
        private const val VFR_STARTUP_FRAMES = 2L
        private const val VFR_BASELINE_DELTAS = 5
        private const val VFR_OUTLIER_LIMIT = 3
        private const val VFR_LOWER_TOLERANCE = 0.5
        private const val VFR_UPPER_TOLERANCE = 1.5

        private val SUPPORTED_MIME_PREFIXES = listOf(
            "video/avc",        // H.264 / AVC
            "video/hevc",       // H.265 / HEVC
            "video/vp8",        // VP8
            "video/vp9",        // VP9
            "video/av01",       // AV1
            "video/mp4v-es",    // MPEG-4 Part 2 (simple profile, older phones)
            "video/3gpp",       // H.263 (3GPP, very old phones)
            "video/x-vnd.on2.vp6", // VP6 (older Samsung/LG phones)
        )

        fun probe(context: Context, uri: Uri): VideoInfo {
            val extractor = MediaExtractor()
            try {
                extractor.setDataSource(context, uri, null)
                val track = selectVideoTrack(extractor)
                val format = extractor.getTrackFormat(track)

                val mime = format.getString(MediaFormat.KEY_MIME)
                    ?: throw VideoError.UnsupportedMimeType("unknown")

                if (SUPPORTED_MIME_PREFIXES.none { mime.startsWith(it) }) {
                    throw VideoError.UnsupportedMimeType(mime)
                }

                val width = format.getInteger(MediaFormat.KEY_WIDTH)
                val height = format.getInteger(MediaFormat.KEY_HEIGHT)
                if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) {
                    throw VideoError.InvalidFrameDimensions(width, height)
                }

                val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION))
                    format.getLong(MediaFormat.KEY_DURATION) else -1L

                // Frame rate is returned as 0f when unavailable — the caller
                // decides the fallback strategy (matching server convention:
                // try metadata, try track, fall back to 30fps with a warning).
                // Some devices store KEY_FRAME_RATE as Integer instead of Float,
                // so we handle both types defensively.
                val frameRate = if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                    try {
                        format.getFloat(MediaFormat.KEY_FRAME_RATE)
                    } catch (_: ClassCastException) {
                        format.getInteger(MediaFormat.KEY_FRAME_RATE).toFloat()
                    }.takeIf { it.isFinite() && it > 0f } ?: 0f
                } else {
                    0f
                }

                return VideoInfo(
                    mime = mime,
                    width = width,
                    height = height,
                    durationUs = durationUs,
                    frameRate = frameRate,
                )
            } finally {
                extractor.release()
            }
        }

        private fun selectVideoTrack(extractor: MediaExtractor): Int {
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME)
                if (mime != null && mime.startsWith("video/")) return i
            }
            throw VideoError.NoVideoTrack()
        }
    }

    // Track which YUV conversion path is used so we log it once per decode session.
    private var loggedYuvPath = false

    fun decode(
        outWidth: Int,
        outHeight: Int,
        frameFilter: (ptsUs: Long, index: Long) -> Boolean = { _, _ -> true },
        squarePadding: Boolean = false,
        shouldCancel: () -> Boolean = { false },
        onFrame: (frame: Bitmap, ptsUs: Long, index: Long) -> Unit,
    ): DecodeResult {
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var decodedFrames = 0L
        var convertedFrames = 0L
        var decodeNs = 0L
        var conversionNs = 0L
        var lastPtsUs = -1L
        var ptsDeltaUs = -1L
        val baselineDeltas = mutableListOf<Long>()
        var vfrOutliers = 0
        var vfrFrameIndex = -1L
        var vfrDeltaUs = -1L
        loggedYuvPath = false

        try {
            extractor.setDataSource(context, uri, null)
            val track = selectVideoTrack(extractor)
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            val mime = format.getString(MediaFormat.KEY_MIME)
                ?: throw VideoError.UnsupportedMimeType("unknown")

            val dec = MediaCodec.createDecoderByType(mime)
            decoder = dec
            dec.configure(format, null, null, 0)
            dec.start()

            // Log decoder details for compatibility debugging.
            val codecName = try { dec.name } catch (_: Throwable) { "unknown" }
            AppLog.log(
                "decoder: name=$codecName mime=$mime " +
                    "${format.getInteger(MediaFormat.KEY_WIDTH)}x${format.getInteger(MediaFormat.KEY_HEIGHT)}"
            )

            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                if (shouldCancel()) throw VideoError.ActivityDestroyed()
                val iterationStart = System.nanoTime()
                var frameConversionNs = 0L
                var pendingBitmap: Bitmap? = null
                var pendingPtsUs = 0L
                var pendingIndex = 0L

                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(TIMEOUT_US)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)
                            ?: throw VideoError.AnalysisFailed(
                                IllegalStateException("decoder returned a null input buffer")
                            )
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            dec.queueInputBuffer(
                                inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = dec.dequeueOutputBuffer(info, TIMEOUT_US)
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val outFormat = dec.outputFormat
                    AppLog.log("decoder output format changed: $outFormat")
                    // Log color format if available — helps diagnose YUV layout issues.
                    if (outFormat.containsKey(MediaFormat.KEY_COLOR_FORMAT)) {
                        AppLog.log("decoder color format: ${outFormat.getInteger(MediaFormat.KEY_COLOR_FORMAT)}")
                    }
                } else if (outIdx >= 0) {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    if (info.size > 0) {
                        val index = decodedFrames
                        decodedFrames++
                        pendingPtsUs = info.presentationTimeUs
                        pendingIndex = index

                        if (lastPtsUs >= 0 && index > VFR_STARTUP_FRAMES) {
                            val delta = pendingPtsUs - lastPtsUs
                            if (delta > 0) {
                                if (ptsDeltaUs < 0) {
                                    baselineDeltas.add(delta)
                                    if (baselineDeltas.size == VFR_BASELINE_DELTAS) {
                                        ptsDeltaUs = baselineDeltas.sorted()[VFR_BASELINE_DELTAS / 2]
                                    }
                                } else if (
                                    delta < ptsDeltaUs * VFR_LOWER_TOLERANCE ||
                                    delta > ptsDeltaUs * VFR_UPPER_TOLERANCE
                                ) {
                                    vfrOutliers++
                                    vfrFrameIndex = index
                                    vfrDeltaUs = delta
                                }
                            }
                        }
                        lastPtsUs = pendingPtsUs

                        if (frameFilter(pendingPtsUs, index)) {
                            val conversionStart = System.nanoTime()
                            val image = dec.getOutputImage(outIdx)
                            try {
                                if (image != null) {
                                    pendingBitmap = yuvImageToBitmap(
                                        image, outWidth, outHeight, squarePadding
                                    )
                                } else {
                                    throw VideoError.AnalysisFailed(
                                        IllegalStateException(
                                            "decoder returned a null image at outIdx=$outIdx pts=$pendingPtsUs"
                                        )
                                    )
                                }
                            } finally {
                                image?.close()
                                frameConversionNs = System.nanoTime() - conversionStart
                            }
                        }
                    }
                    dec.releaseOutputBuffer(outIdx, false)
                    if (eos) outputDone = true
                }

                decodeNs += System.nanoTime() - iterationStart - frameConversionNs
                conversionNs += frameConversionNs
                val bitmap = pendingBitmap
                if (bitmap != null) {
                    convertedFrames++
                    try {
                        onFrame(bitmap, pendingPtsUs, pendingIndex)
                    } finally {
                        bitmap.recycle()
                    }
                }
            }

            if (vfrOutliers > 0) {
                val message =
                    "VFR check: $vfrOutliers timestamp outlier(s); " +
                        "last frame=$vfrFrameIndex delta=${vfrDeltaUs}us baseline=${ptsDeltaUs}us"
                if (vfrOutliers >= VFR_OUTLIER_LIMIT) {
                    AppLog.error(message)
                    throw VideoError.VariableFrameRate()
                }
                AppLog.fallback("$message; tolerated as isolated encoder jitter")
            }

            return DecodeResult(
                decodedFrames = decodedFrames,
                convertedFrames = convertedFrames,
                decodeMs = decodeNs / 1_000_000,
                conversionMs = conversionNs / 1_000_000,
            )
        } finally {
            try { decoder?.stop() } catch (_: Throwable) {}
            try { decoder?.release() } catch (_: Throwable) {}
            extractor.release()
        }
    }

    private fun yuvImageToBitmap(
        image: Image,
        outW: Int,
        outH: Int,
        squarePadding: Boolean,
    ): Bitmap {
        if (image.format != ImageFormat.YUV_420_888) {
            throw VideoError.UnsupportedYuvFormat(image.format)
        }
        val w = image.width
        val h = image.height
        if (w <= 0 || h <= 0 || w % 2 != 0 || h % 2 != 0) {
            throw VideoError.InvalidFrameDimensions(w, h)
        }
        val crop = image.cropRect
        if (crop.left < 0 || crop.top < 0 || crop.right > w || crop.bottom > h ||
            crop.width() <= 0 || crop.height() <= 0
        ) {
            throw VideoError.InvalidCropRect(crop.toString(), w, h)
        }

        val yP = image.planes[0]
        val uP = image.planes[1]
        val vP = image.planes[2]

        val yMat = Mat(h, w, CvType.CV_8UC1, yP.buffer, yP.rowStride.toLong())
        val rgba = Mat()
        try {
            var converted = false

            // Fast path: semi-planar NV12/NV21 (pixelStride=2, adjacent U/V planes).
            // Used by most modern Qualcomm Adreno and ARM Mali decoders.
            if (yP.pixelStride == 1 && uP.pixelStride == 2 && vP.pixelStride == 2) {
                val uMat = Mat(h / 2, w / 2, CvType.CV_8UC2, uP.buffer, uP.rowStride.toLong())
                val vMat = Mat(h / 2, w / 2, CvType.CV_8UC2, vP.buffer, vP.rowStride.toLong())
                try {
                    when (vMat.dataAddr() - uMat.dataAddr()) {
                        1L -> {
                            Imgproc.cvtColorTwoPlane(yMat, uMat, rgba, Imgproc.COLOR_YUV2RGBA_NV12)
                            converted = true
                            logYuvPathOnce("NV12 (semi-planar, fast path)")
                        }
                        -1L -> {
                            Imgproc.cvtColorTwoPlane(yMat, vMat, rgba, Imgproc.COLOR_YUV2RGBA_NV21)
                            converted = true
                            logYuvPathOnce("NV21 (semi-planar, fast path)")
                        }
                    }
                } finally {
                    uMat.release()
                    vMat.release()
                }
            }

            // Compatibility path: fully planar I420/YV12 (pixelStride=1 for all planes).
            // Used by many older devices, software decoders, and some MediaTek/Spreadtrum
            // hardware. Copies each plane into a packed I420 buffer respecting
            // rowStride and pixelStride, then converts via OpenCV.
            if (!converted) {
                val packed = ByteArray(w * h * 3 / 2)
                var offset = copyPlane(yP, w, h, packed, 0)
                offset = copyPlane(uP, w / 2, h / 2, packed, offset)
                copyPlane(vP, w / 2, h / 2, packed, offset)
                val yuv = Mat(h * 3 / 2, w, CvType.CV_8UC1)
                try {
                    yuv.put(0, 0, packed)
                    Imgproc.cvtColor(yuv, rgba, Imgproc.COLOR_YUV2RGBA_I420)
                    converted = true
                    logYuvPathOnce(
                        "I420 (planar, compatibility path) " +
                            "yStride=${yP.rowStride} uStride=${uP.rowStride} vStride=${vP.rowStride} " +
                            "yPix=${yP.pixelStride} uPix=${uP.pixelStride} vPix=${vP.pixelStride}"
                    )
                } finally {
                    yuv.release()
                }
            }

            if (!converted) {
                throw VideoError.UnsupportedYuvLayout(
                    "could not determine YUV layout: " +
                        "yPix=${yP.pixelStride} uPix=${uP.pixelStride} vPix=${vP.pixelStride} " +
                        "yStride=${yP.rowStride} uStride=${uP.rowStride} vStride=${vP.rowStride}"
                )
            }

            val cropped = rgba.submat(Rect(crop.left, crop.top, crop.width(), crop.height()))
            val scaled = Mat()
            val padded = Mat()
            try {
                if (squarePadding) {
                    val content = VideoGeometry.fitInside(
                        cropped.cols(), cropped.rows(), outW, outH
                    )
                    Imgproc.resize(
                        cropped,
                        scaled,
                        Size(content.width.toDouble(), content.height.toDouble()),
                        0.0,
                        0.0,
                        Imgproc.INTER_AREA,
                    )
                    padded.create(outH, outW, scaled.type())
                    padded.setTo(Scalar(0.0, 0.0, 0.0, 255.0))
                    val roi = padded.submat(
                        Rect(content.xOffset, content.yOffset, content.width, content.height)
                    )
                    try {
                        scaled.copyTo(roi)
                    } finally {
                        roi.release()
                    }
                    val bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                    Utils.matToBitmap(padded, bitmap)
                    return bitmap
                }
                Imgproc.resize(
                    cropped, scaled, Size(outW.toDouble(), outH.toDouble()),
                    0.0, 0.0, Imgproc.INTER_AREA
                )
                val bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                Utils.matToBitmap(scaled, bitmap)
                return bitmap
            } finally {
                scaled.release()
                padded.release()
                cropped.release()
            }
        } finally {
            rgba.release()
            yMat.release()
        }
    }

    private fun logYuvPathOnce(path: String) {
        if (!loggedYuvPath) {
            loggedYuvPath = true
            if (path.contains("fast path")) {
                AppLog.optimization("YUV conversion: $path")
            } else {
                AppLog.fallback("YUV conversion: $path")
            }
        }
    }

    /**
     * Copies a YUV plane into a packed destination buffer, respecting rowStride and
     * pixelStride. Handles both byte-packed (pixelStride=1) and strided layouts.
     */
    private fun copyPlane(
        plane: Image.Plane,
        width: Int,
        height: Int,
        destination: ByteArray,
        initialOffset: Int,
    ): Int {
        val buffer = plane.buffer.duplicate()
        var offset = initialOffset
        for (row in 0 until height) {
            val rowStart = row * plane.rowStride
            if (plane.pixelStride == 1) {
                buffer.position(rowStart)
                buffer.get(destination, offset, width)
            } else {
                for (col in 0 until width) {
                    destination[offset + col] = buffer.get(rowStart + col * plane.pixelStride)
                }
            }
            offset += width
        }
        return offset
    }
}

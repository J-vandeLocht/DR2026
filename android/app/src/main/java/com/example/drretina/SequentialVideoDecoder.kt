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
    )

    data class DecodeResult(
        val decodedFrames: Long,
        val convertedFrames: Long,
        val decodeMs: Long,
        val conversionMs: Long,
    )

    companion object {
        private const val TIMEOUT_US = 10_000L

        fun probe(context: Context, uri: Uri): VideoInfo {
            val extractor = MediaExtractor()
            try {
                extractor.setDataSource(context, uri, null)
                val track = selectVideoTrack(extractor)
                val format = extractor.getTrackFormat(track)
                return VideoInfo(
                    mime = format.getString(MediaFormat.KEY_MIME) ?: "",
                    width = format.getInteger(MediaFormat.KEY_WIDTH),
                    height = format.getInteger(MediaFormat.KEY_HEIGHT),
                    durationUs = if (format.containsKey(MediaFormat.KEY_DURATION))
                        format.getLong(MediaFormat.KEY_DURATION) else -1L,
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
            throw IllegalStateException("no video track found")
        }
    }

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
        try {
            extractor.setDataSource(context, uri, null)
            val track = selectVideoTrack(extractor)
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            val mime = format.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalStateException("video track has no MIME type")

            val dec = MediaCodec.createDecoderByType(mime)
            decoder = dec
            dec.configure(format, null, null, 0)
            dec.start()
            AppLog.log(
                "decoder started: $mime ${format.getInteger(MediaFormat.KEY_WIDTH)}x" +
                    "${format.getInteger(MediaFormat.KEY_HEIGHT)}, buffer-mode output"
            )

            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                if (shouldCancel()) throw InterruptedException("video decoding cancelled")
                val iterationStart = System.nanoTime()
                var frameConversionNs = 0L
                var pendingBitmap: Bitmap? = null
                var pendingPtsUs = 0L
                var pendingIndex = 0L

                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(TIMEOUT_US)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)
                            ?: throw IllegalStateException("decoder returned a null input buffer")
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
                    AppLog.log("decoder output format changed: ${dec.outputFormat}")
                } else if (outIdx >= 0) {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    if (info.size > 0) {
                        val index = decodedFrames
                        decodedFrames++
                        pendingPtsUs = info.presentationTimeUs
                        pendingIndex = index
                        if (frameFilter(pendingPtsUs, index)) {
                            val conversionStart = System.nanoTime()
                            val image = dec.getOutputImage(outIdx)
                            try {
                                if (image != null) {
                                    pendingBitmap = yuvImageToBitmap(
                                        image, outWidth, outHeight, squarePadding
                                    )
                                } else {
                                    throw IllegalStateException(
                                        "decoder returned a null image at outIdx=$outIdx pts=$pendingPtsUs"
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
            throw IllegalStateException("unsupported decoder image format: ${image.format}")
        }
        val w = image.width
        val h = image.height
        if (w <= 0 || h <= 0 || w % 2 != 0 || h % 2 != 0) {
            throw IllegalStateException("unsupported YUV420 frame size: ${w}x$h")
        }
        val crop = image.cropRect
        if (crop.left < 0 || crop.top < 0 || crop.right > w || crop.bottom > h ||
            crop.width() <= 0 || crop.height() <= 0
        ) {
            throw IllegalStateException("invalid decoder crop $crop for ${w}x$h")
        }

        val yP = image.planes[0]
        val uP = image.planes[1]
        val vP = image.planes[2]
        val yMat = Mat(h, w, CvType.CV_8UC1, yP.buffer, yP.rowStride.toLong())
        val rgba = Mat()
        try {
            var converted = false
            if (uP.pixelStride == 2 && vP.pixelStride == 2) {
                val uMat = Mat(h / 2, w / 2, CvType.CV_8UC2, uP.buffer, uP.rowStride.toLong())
                val vMat = Mat(h / 2, w / 2, CvType.CV_8UC2, vP.buffer, vP.rowStride.toLong())
                try {
                    when (vMat.dataAddr() - uMat.dataAddr()) {
                        1L -> {
                            Imgproc.cvtColorTwoPlane(
                                yMat, uMat, rgba, Imgproc.COLOR_YUV2RGBA_NV12
                            )
                            converted = true
                        }
                        -1L -> {
                            Imgproc.cvtColorTwoPlane(
                                yMat, vMat, rgba, Imgproc.COLOR_YUV2RGBA_NV21
                            )
                            converted = true
                        }
                    }
                } finally {
                    uMat.release()
                    vMat.release()
                }
            }

            if (!converted) {
                val packed = ByteArray(w * h * 3 / 2)
                var offset = copyPlane(yP, w, h, packed, 0)
                offset = copyPlane(uP, w / 2, h / 2, packed, offset)
                copyPlane(vP, w / 2, h / 2, packed, offset)
                val yuv = Mat(h * 3 / 2, w, CvType.CV_8UC1)
                try {
                    yuv.put(0, 0, packed)
                    Imgproc.cvtColor(yuv, rgba, Imgproc.COLOR_YUV2RGBA_I420)
                } finally {
                    yuv.release()
                }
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

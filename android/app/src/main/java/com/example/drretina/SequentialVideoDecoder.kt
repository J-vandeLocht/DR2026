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
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Sequential .mp4 frame decoder: the canonical alternative to
 * MediaMetadataRetriever.getFrameAtTime() when reading many frames.
 *
 * getFrameAtTime() is a RANDOM-ACCESS api: every call seeks to the nearest preceding
 * keyframe and decodes forward to the requested timestamp (~300 ms per call on a phone
 * for 1080p30 with a 1 s GOP). Decoding the video once, strictly in presentation
 * order, with MediaExtractor + MediaCodec (hardware decoder) decodes each frame
 * exactly once, at single-digit ms per frame. This is the standard loop of AOSP's
 * ExtractMpegFramesTest (bigflake), GFXBench's VideoFrameExtractor and Telegram's
 * Mp4FrameExtractor.
 *
 * Output is BUFFER MODE (no Surface) + getOutputImage(): frames arrive as YUV_420_888
 * Image buffers with info.size > 0, converted to ARGB_8888 Bitmaps scaled to
 * (outWidth x outHeight) via OpenCV. Buffer mode is used deliberately instead of a
 * Surface/ImageReader: on some devices (e.g. Samsung HEVC decoders) rendering into an
 * RGBA_8888 ImageReader surface crashes natively, while buffer-mode output is plain
 * memory and vendor-robust.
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
        val frames: Long,   // frames delivered to onFrame
        val decodeMs: Long, // wall time inside the codec loop (excludes onFrame)
    )

    companion object {
        private const val TIMEOUT_US = 10_000L

        /** Metadata only (video track format); cheap, decodes nothing. */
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

    /**
     * Decodes the whole video in presentation order. [onFrame] is called once per
     * decoded frame, scaled to (outWidth x outHeight), with the frame's presentation
     * timestamp (us) and 0-based index. Runs on the calling thread -- call from a
     * background thread.
     */
    fun decode(
        outWidth: Int,
        outHeight: Int,
        onFrame: (frame: Bitmap, ptsUs: Long, index: Long) -> Unit,
    ): DecodeResult {
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var frames = 0L
        var decodeNs = 0L
        try {
            extractor.setDataSource(context, uri, null)
            val track = selectVideoTrack(extractor)
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            val mime = format.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalStateException("video track has no MIME type")

            // The extractor's format carries the codec-specific data (csd-0/csd-1);
            // the decoder must be configured with it (bigflake / GFXBench pattern).
            val dec = MediaCodec.createDecoderByType(mime)
            decoder = dec
            // null surface -> buffer mode; frames come out via getOutputImage().
            dec.configure(format, null, null, 0)
            dec.start()
            AppLog.log("decoder started: $mime ${format.getInteger(MediaFormat.KEY_WIDTH)}x" +
                "${format.getInteger(MediaFormat.KEY_HEIGHT)}, buffer-mode output")

            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                val t0 = System.nanoTime()
                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(TIMEOUT_US)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)
                            ?: throw IllegalStateException("decoder returned a null input buffer")
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            dec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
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
                    // buffer mode: real frames have info.size > 0 (unlike surface mode)
                    if (info.size > 0) {
                        val image = dec.getOutputImage(outIdx)
                        if (image != null) {
                            try {
                                onFrame(yuvImageToBitmap(image, outWidth, outHeight), info.presentationTimeUs, frames)
                            } finally {
                                image.close()
                            }
                            frames++
                        } else {
                            AppLog.log("getOutputImage returned null at outIdx=$outIdx pts=${info.presentationTimeUs}")
                        }
                    }
                    dec.releaseOutputBuffer(outIdx, false)
                    decodeNs += System.nanoTime() - t0
                    if (eos) outputDone = true
                }
            }
            return DecodeResult(frames, decodeNs / 1_000_000)
        } finally {
            try { decoder?.stop() } catch (_: Throwable) {}
            try { decoder?.release() } catch (_: Throwable) {}
            extractor.release()
        }
    }

    /**
     * YUV_420_888 Image -> ARGB_8888 Bitmap scaled to (outW x outH).
     * Handles both planar (I420) and semi-planar (NV12) chroma layouts by reading
     * per-pixel with the plane strides; packs into NV12 and converts via OpenCV.
     */
    private fun yuvImageToBitmap(image: Image, outW: Int, outH: Int): Bitmap {
        if (image.format != ImageFormat.YUV_420_888) {
            throw IllegalStateException("unsupported decoder image format: ${image.format}")
        }
        val w = image.width
        val h = image.height
        val yP = image.planes[0]
        val uP = image.planes[1]
        val vP = image.planes[2]
        val nv12 = ByteArray(w * h * 3 / 2)

        val yBuf = yP.buffer
        if (yP.pixelStride == 1 && yP.rowStride == w) {
            var off = 0
            for (r in 0 until h) {
                yBuf.position(r * yP.rowStride)
                yBuf.get(nv12, off, w)
                off += w
            }
        } else {
            var off = 0
            for (r in 0 until h) {
                val base = r * yP.rowStride
                for (c in 0 until w) nv12[off + c] = yBuf.get(base + c * yP.pixelStride)
                off += w
            }
        }

        val uBuf = uP.buffer
        val vBuf = vP.buffer
        var coff = w * h
        for (r in 0 until h / 2) {
            val uBase = r * uP.rowStride
            val vBase = r * vP.rowStride
            for (c in 0 until w / 2) {
                nv12[coff] = vBuf.get(vBase + c * vP.pixelStride)     // V first (NV12 order)
                nv12[coff + 1] = uBuf.get(uBase + c * uP.pixelStride) // then U
                coff += 2
            }
        }

        val yuv = Mat(h * 3 / 2, w, CvType.CV_8UC1)
        yuv.put(0, 0, nv12)
        val bgr = Mat()
        Imgproc.cvtColor(yuv, bgr, Imgproc.COLOR_YUV2BGR_NV12)
        yuv.release()
        val scaled = Mat()
        Imgproc.resize(bgr, scaled, Size(outW.toDouble(), outH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        bgr.release()
        val bmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(scaled, bmp)
        scaled.release()
        return bmp
    }
}

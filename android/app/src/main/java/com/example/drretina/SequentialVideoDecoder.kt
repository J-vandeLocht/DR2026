package com.example.drretina

import android.content.Context
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.media.Image
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.nio.ByteBuffer

/**
 * Sequential .mp4 frame decoder: the canonical alternative to
 * MediaMetadataRetriever.getFrameAtTime() when reading many frames.
 *
 * getFrameAtTime() is a RANDOM-ACCESS api: every call seeks to the nearest preceding
 * keyframe and decodes forward to the requested timestamp (~300 ms per call on a phone
 * for 1080p30 with a 1 s GOP). Decoding the video once, strictly in presentation
 * order, with MediaExtractor + MediaCodec (hardware decoder) decodes each frame
 * exactly once, at single-digit ms per frame.
 *
 * This is the standard pattern used by AOSP's ExtractMpegFramesTest (bigflake),
 * GFXBench's VideoFrameExtractor, Google AI Edge litert-samples and video libraries
 * such as light-compressor's FrameGrabber.
 *
 * Frames are delivered as ARGB_8888 Bitmaps scaled to (outWidth x outHeight) by the
 * decoder itself (the ImageReader surface size), together with the frame's
 * presentation timestamp in microseconds and its 0-based decode index.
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
        private const val MAX_IMAGES = 3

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
        val reader = ImageReader.newInstance(outWidth, outHeight, PixelFormat.RGBA_8888, MAX_IMAGES)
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
            dec.configure(format, reader.surface, null, 0)
            dec.start()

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
                    // the ImageReader surface fixes the output size; nothing to do
                } else if (outIdx >= 0) {
                    // Surface output: info.size is 0 for every frame -- the picture goes
                    // to the ImageReader surface via releaseOutputBuffer(render=true), so
                    // do NOT gate on info.size here (that silently drops every frame).
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    dec.releaseOutputBuffer(outIdx, !eos)
                    // the rendered frame reaches the ImageReader asynchronously;
                    // give it a short bounded chance before giving up on it
                    var image = reader.acquireNextImage()
                    var waitedMs = 0
                    while (image == null && waitedMs < 50) {
                        Thread.sleep(2)
                        waitedMs += 2
                        image = reader.acquireNextImage()
                    }
                    if (image != null) {
                        try {
                            onFrame(imageToBitmap(image), info.presentationTimeUs, frames)
                        } finally {
                            image.close()
                        }
                        frames++
                    } else {
                        AppLog.log("decoder output buffer outIdx=$outIdx pts=${info.presentationTimeUs} produced no image")
                    }
                    decodeNs += System.nanoTime() - t0
                    if (eos) outputDone = true
                }
            }
            return DecodeResult(frames, decodeNs / 1_000_000)
        } finally {
            try { decoder?.stop() } catch (_: Throwable) {}
            try { decoder?.release() } catch (_: Throwable) {}
            reader.close()
            extractor.release()
        }
    }

    /** RGBA_8888 Image (single plane) -> ARGB_8888 Bitmap, handling row padding. */
    private fun imageToBitmap(image: Image): Bitmap {
        val w = image.width
        val h = image.height
        val plane = image.planes[0]
        val buf = plane.buffer
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        if (plane.pixelStride == 4 && plane.rowStride == w * 4) {
            buf.position(0)
            bmp.copyPixelsFromBuffer(buf)
        } else {
            val px = ByteArray(w * h * 4)
            val row = ByteArray(plane.rowStride)
            for (r in 0 until h) {
                buf.position(r * plane.rowStride)
                buf.get(row, 0, plane.rowStride.coerceAtMost(buf.remaining()))
                for (c in 0 until w) {
                    System.arraycopy(row, c * plane.pixelStride, px, (r * w + c) * 4, 4)
                }
            }
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(px))
        }
        return bmp
    }
}

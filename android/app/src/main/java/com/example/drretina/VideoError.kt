package com.example.drretina

/**
 * Typed errors for video processing. Every failure is explicit — no silent fallbacks.
 * Each error carries a user-facing message with actionable remediation hints.
 */
sealed class VideoError(message: String, cause: Throwable? = null) : Exception(message, cause) {

    class ModelMissing(assetName: String) : VideoError(
        "Model file '$assetName' is missing from app assets.\n" +
            "See android/README.md for how to export and copy the .onnx models."
    )

    class ModelInputMismatch(
        modelName: String,
        expected: Int,
        actual: Int,
    ) : VideoError(
        "Model '$modelName' expects ${expected}x$expected input but app requires ${actual}x$actual.\n" +
            "Re-export the model at ${actual}x$actual or update MODEL_INPUT."
    )

    class OpenCVInitFailed : VideoError(
        "OpenCV native libraries failed to load.\n" +
            "This device/ABI is not supported. Try a different device."
    )

    class NoVideoTrack : VideoError(
        "No video track found in the selected file.\n" +
            "Please choose a valid video file."
    )

    class UnsupportedMimeType(mime: String) : VideoError(
        "Unsupported video codec: '$mime'.\n" +
            "Please use H.264/AVC or H.265/HEVC MP4. Try re-encoding the video."
    )

    class UnsupportedYuvFormat(format: Int) : VideoError(
        "Unsupported decoder output format (code $format).\n" +
            "This device's hardware decoder uses a non-standard YUV layout.\n" +
            "Try re-encoding the video or using a different device."
    )

    class UnsupportedYuvLayout(detail: String) : VideoError(
        "Unsupported YUV plane layout: $detail\n" +
            "This device's hardware decoder uses a memory layout that cannot be safely converted.\n" +
            "Try re-encoding the video or using a different device."
    )

    class InvalidFrameDimensions(width: Int, height: Int) : VideoError(
        "Invalid video dimensions ${width}x$height.\n" +
            "Width and height must be positive even numbers.\n" +
            "Try re-encoding the video."
    )

    class InvalidCropRect(crop: String, frameW: Int, frameH: Int) : VideoError(
        "Decoder returned invalid crop rectangle $crop for ${frameW}x$frameH frame.\n" +
            "The video may be corrupted. Try re-encoding it."
    )

    class FpsUnavailable : VideoError(
        "Could not determine the video's frame rate from metadata.\n" +
            "The frame rate must be reliably known to sample frames correctly.\n" +
            "Try re-encoding the video with a constant frame rate (CFR)."
    )

    class VariableFrameRate : VideoError(
        "Variable frame rate (VFR) video detected.\n" +
            "Frame timestamps are not uniformly spaced, which would produce incorrect sampling.\n" +
            "Please re-encode to constant frame rate (CFR), e.g.:\n" +
            "  ffmpeg -i input.mp4 -r 30 -vsync cfr output.mp4"
    )

    class UnsupportedRotation(rotation: Int) : VideoError(
        "Unsupported video rotation: $rotation degrees.\n" +
            "Only 0, 90, 180, and 270 degrees are supported.\n" +
            "Try re-encoding the video with standard rotation metadata."
    )

    class NoPredictionsProduced : VideoError(
        "No predictions were produced.\n" +
            "The video may be empty, corrupted, or contain no detectable retina.\n" +
            "Try a different video or re-capture with the retina clearly visible."
    )

    class PredictionCountMismatch(
        expectedSeg: Int,
        actualSeg: Int,
        expectedCls: Int,
        actualCls: Int,
    ) : VideoError(
        "Prediction count mismatch: seg expected=$expectedSeg actual=$actualSeg, " +
            "cls expected=$expectedCls actual=$actualCls.\n" +
            "The video may be corrupted. Try re-encoding it."
    )

    class SegMaskSequenceBroken(expected: Int, got: Int) : VideoError(
        "Seg mask sequence broken: expected index $expected, got $got.\n" +
            "Frames may have been dropped or delivered out of order by the decoder.\n" +
            "Try re-encoding the video."
    )

    class PlaybackDecodeFailed(cause: Throwable) : VideoError(
        "Video playback decoding failed: ${cause.message}",
        cause,
    )

    class AnalysisFailed(cause: Throwable) : VideoError(
        "Video analysis failed: ${cause.message}",
        cause,
    )

    class InvalidPredictionsFile(detail: String) : VideoError(
        "Predictions file is invalid: $detail"
    )

    class ActivityDestroyed : VideoError("Activity was destroyed during processing.")

    class SegFpsExceedsClsFps(
        segFps: Float,
        clsFps: Float,
    ) : VideoError(
        "Seg FPS ($segFps) cannot be higher than cls FPS ($clsFps).\n" +
            "Seg masks are interpolated for cls frames — seg must sample " +
            "at the same or lower rate than cls.\n" +
            "The sliders enforce this automatically, but if you see this " +
            "error, please report it as a bug."
    )

    // ─── Resource-related errors with remediation hints ───

    class PendingQueueOverflow(
        queueSize: Int,
        maxSize: Int,
        segStep: Int,
        clsStep: Int,
    ) : VideoError(
        "Too many frames waiting for segmentation ($queueSize > $maxSize).\n" +
            "This happens when cls FPS is much higher than seg FPS " +
            "(segStep=$segStep, clsStep=$clsStep).\n\n" +
            "To fix, try one of:\n" +
            "  • Lower the cls FPS (fewer frames to process)\n" +
            "  • Raise the seg FPS (masks available more often)\n" +
            "  • Trim the video to a shorter clip"
    )

    class OutOfMemoryDuringAnalysis(
        durationSec: Double,
        estimatedFrames: Int,
        segStep: Int,
        clsStep: Int,
    ) : VideoError(
        "Ran out of memory while processing this video " +
            "(${{"%.1f".format(durationSec)}}s, ~$estimatedFrames frames).\n\n" +
            "To fix, try one of:\n" +
            "  • Lower the cls FPS (less memory & compute)\n" +
            "  • Raise the seg FPS (smaller pending queue)\n" +
            "  • Trim the video to a shorter clip\n" +
            "  • Re-capture at a lower resolution\n" +
            "  • Close other apps and try again"
    )

    class AnalysisTooSlow(
        elapsedSec: Double,
        estimatedTotalSec: Double,
    ) : VideoError(
        "Analysis is taking too long (${{"%.1f".format(elapsedSec)}}s elapsed, " +
            "estimated ${{"%.1f".format(estimatedTotalSec)}}s total).\n\n" +
            "To speed up, try one of:\n" +
            "  • Lower the cls FPS (fewer classifications)\n" +
            "  • Lower the seg FPS (fewer segmentations)\n" +
            "  • Trim the video to a shorter clip"
    )
}

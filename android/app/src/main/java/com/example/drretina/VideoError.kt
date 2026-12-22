package com.example.drretina

/**
 * Typed errors for video processing. Every failure is explicit — no silent fallbacks.
 * Each error carries a user-facing message and a technical detail for the log.
 */
sealed class VideoError(message: String, cause: Throwable? = null) : Exception(message, cause) {

    class ModelMissing(assetName: String) : VideoError(
        "Model file '$assetName' is missing from app assets. " +
            "See android/README.md for how to export and copy the .onnx models."
    )

    class ModelInputMismatch(
        modelName: String,
        expected: Int,
        actual: Int,
    ) : VideoError(
        "Model '$modelName' expects ${expected}x$expected input but app requires ${actual}x$actual. " +
            "Re-export the model at ${actual}x$actual or update MODEL_INPUT."
    )

    class OpenCVInitFailed : VideoError(
        "OpenCV native libraries failed to load. This device/ABI is not supported."
    )

    class NoVideoTrack : VideoError(
        "No video track found in the selected file. Please choose a valid video."
    )

    class UnsupportedMimeType(mime: String) : VideoError(
        "Unsupported video codec: '$mime'. Please use H.264/AVC or H.265/HEVC MP4."
    )

    class UnsupportedYuvFormat(format: Int) : VideoError(
        "Unsupported decoder output format (code $format). " +
            "This device's hardware decoder uses a non-standard YUV layout that is not supported. " +
            "Try a different device or re-encode the video."
    )

    class UnsupportedYuvLayout(detail: String) : VideoError(
        "Unsupported YUV plane layout: $detail. " +
            "This device's hardware decoder uses a memory layout that cannot be safely converted."
    )

    class InvalidFrameDimensions(width: Int, height: Int) : VideoError(
        "Invalid video dimensions ${width}x$height. " +
            "Width and height must be positive even numbers."
    )

    class InvalidCropRect(crop: String, frameW: Int, frameH: Int) : VideoError(
        "Decoder returned invalid crop rectangle $crop for ${frameW}x$frameH frame."
    )

    class FpsUnavailable : VideoError(
        "Could not determine the video's frame rate from metadata. " +
            "The frame rate must be reliably known to sample frames correctly. " +
            "Try re-encoding the video with a constant frame rate."
    )

    class VariableFrameRate : VideoError(
        "Variable frame rate (VFR) videos are not supported. " +
            "Frame timestamps are not uniformly spaced, which would produce incorrect sampling. " +
            "Please re-encode to constant frame rate (CFR)."
    )

    class UnsupportedRotation(rotation: Int) : VideoError(
        "Unsupported video rotation: $rotation degrees. " +
            "Only 0, 90, 180, and 270 degrees are supported."
    )

    class VideoTooLong(
        durationSec: Double,
        maxSec: Int,
        estimatedFrames: Int,
        maxFrames: Int,
    ) : VideoError(
        "Video is too long (${"%.1f".format(durationSec)}s, ~$estimatedFrames frames). " +
            "Maximum supported: ${maxSec}s / $maxFrames frames. " +
            "Please trim the video before processing."
    )

    class NoPredictionsProduced : VideoError(
        "No predictions were produced. The video may be empty, corrupted, or contain no detectable retina."
    )

    class PredictionCountMismatch(
        expectedSeg: Int,
        actualSeg: Int,
        expectedCls: Int,
        actualCls: Int,
    ) : VideoError(
        "Prediction count mismatch: seg expected=$expectedSeg actual=$actualSeg, " +
            "cls expected=$expectedCls actual=$actualCls. The video may be corrupted."
    )

    class SegMaskSequenceBroken(expected: Int, got: Int) : VideoError(
        "Seg mask sequence broken: expected index $expected, got $got. " +
            "Frames may have been dropped or delivered out of order by the decoder."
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
}

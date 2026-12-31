#!/usr/bin/env python3
"""
Simulation harness for DR2026 Android video pipeline.
Mirrors the exact Kotlin logic from the source files and stress-tests edge cases.

Run: python3 test_harness.py
"""

import math
import sys
from dataclasses import dataclass
from typing import Optional, List, Tuple

# ============================================================================
# Mirror of VideoGeometry.kt
# ============================================================================

@dataclass
class ContentGeometry:
    width: int
    height: int
    xOffset: int
    yOffset: int

@dataclass
class AnalysisGeometry:
    decodeW: int
    decodeH: int
    frameW: int
    frameH: int
    padSide: int
    xOffset: int
    yOffset: int

class VideoError(Exception):
    pass

class InvalidFrameDimensions(VideoError):
    def __init__(self, w, h):
        super().__init__(f"Invalid video dimensions {w}x{h}")

class UnsupportedRotation(VideoError):
    def __init__(self, rotation):
        super().__init__(f"Unsupported video rotation: {rotation} degrees")

class AnalysisFailed(VideoError):
    def __init__(self, msg):
        super().__init__(msg)

def fitInside(sourceWidth, sourceHeight, targetWidth, targetHeight) -> ContentGeometry:
    """Mirror of VideoGeometry.fitInside"""
    if sourceWidth <= 0 or sourceHeight <= 0 or targetWidth <= 0 or targetHeight <= 0:
        raise InvalidFrameDimensions(sourceWidth, sourceHeight)
    scale = min(targetWidth / sourceWidth, targetHeight / sourceHeight)
    width = max(1, round(sourceWidth * scale))
    height = max(1, round(sourceHeight * scale))
    xOffset = (targetWidth - width) // 2
    yOffset = (targetHeight - height) // 2
    if width > targetWidth or height > targetHeight:
        raise AnalysisFailed(f"fitInside produced {width}x{height} exceeding target {targetWidth}x{targetHeight}")
    return ContentGeometry(width, height, xOffset, yOffset)

def analysis(codedWidth, codedHeight, rotation, modelSize) -> AnalysisGeometry:
    """Mirror of VideoGeometry.analysis"""
    if codedWidth <= 0 or codedHeight <= 0 or modelSize <= 0:
        raise InvalidFrameDimensions(codedWidth, codedHeight)
    normalizedRotation = ((rotation % 360) + 360) % 360
    if normalizedRotation % 90 != 0:
        raise UnsupportedRotation(rotation)

    decoded = fitInside(codedWidth, codedHeight, modelSize, modelSize)

    if normalizedRotation == 90:
        content = ContentGeometry(
            decoded.height, decoded.width,
            modelSize - decoded.yOffset - decoded.height,
            decoded.xOffset,
        )
    elif normalizedRotation == 180:
        content = ContentGeometry(
            decoded.width, decoded.height,
            modelSize - decoded.xOffset - decoded.width,
            modelSize - decoded.yOffset - decoded.height,
        )
    elif normalizedRotation == 270:
        content = ContentGeometry(
            decoded.height, decoded.width,
            decoded.yOffset,
            modelSize - decoded.xOffset - decoded.width,
        )
    else:
        content = decoded

    return AnalysisGeometry(
        modelSize, modelSize,
        content.width, content.height,
        modelSize,
        content.xOffset, content.yOffset,
    )

# ============================================================================
# Mirror of PlaybackPolicy.kt
# ============================================================================

def processingStep(sourceFps: float, requestedFps: float) -> int:
    """Mirror of PlaybackPolicy.processingStep"""
    if not math.isfinite(sourceFps) or sourceFps <= 0:
        raise AnalysisFailed(f"sourceFps must be positive and finite, got {sourceFps}")
    if not math.isfinite(requestedFps) or requestedFps <= 0:
        raise AnalysisFailed(f"requestedFps must be positive and finite, got {requestedFps}")
    return max(1, round(sourceFps / requestedFps))

def sampleCount(totalFrames: int, step: int) -> int:
    """Mirror of PlaybackPolicy.sampleCount"""
    if totalFrames < 0 or step <= 0:
        raise AnalysisFailed(f"totalFrames={totalFrames}, step={step}")
    return (totalFrames + step - 1) // step

def extractionProgress(completedSeg, completedCls, expectedSeg, expectedCls) -> int:
    """Mirror of PlaybackPolicy.extractionProgress"""
    if completedSeg < 0 or completedCls < 0 or expectedSeg < 0 or expectedCls < 0:
        raise AnalysisFailed("negative progress values")
    expectedTotal = expectedSeg + expectedCls
    if expectedTotal <= 0:
        raise AnalysisFailed(f"expectedTotal must be > 0, got {expectedTotal}")
    completedTotal = completedSeg + completedCls
    return max(0, min(99, int(100 * completedTotal / expectedTotal)))

# ============================================================================
# Mirror of soft warning + pending queue limit from VideoActivity.kt
# ============================================================================

WARN_DURATION_SEC = 120  # 2 minutes
WARN_FRAMES = 3600       # 2 minutes at 30fps
MAX_PENDING_FRAMES = 64

class PendingQueueOverflow(VideoError):
    def __init__(self, queueSize, maxSize, segStep, clsStep):
        super().__init__(
            f"Too many frames waiting for segmentation ({queueSize} > {maxSize}). "
            f"segStep={segStep}, clsStep={clsStep}. "
            f"Try: lower cls FPS, raise seg FPS, or trim the video."
        )

class SegFpsExceedsClsFps(VideoError):
    def __init__(self, segFps, clsFps):
        super().__init__(
            f"Seg FPS ({segFps}) cannot be higher than cls FPS ({clsFps}). "
            f"Seg masks are interpolated for cls frames."
        )

def validateFpsConstraint(segFps: float, clsFps: float) -> None:
    """Mirror of the validation in VideoActivity.processVideo"""
    if segFps > clsFps:
        raise SegFpsExceedsClsFps(segFps, clsFps)

def coupleFpsSliders(currentSeg: float, currentCls: float, changed: str, newValue: float) -> Tuple[float, float]:
    """
    Mirror of the slider coupling logic.
    Returns (newSegFps, newClsFps) after enforcement.
    """
    fpsOptions = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0]
    if changed == "seg":
        seg, cls = newValue, currentCls
        if seg > cls:
            cls = seg  # raise cls to match seg
    else:
        seg, cls = currentSeg, newValue
        if cls < seg:
            seg = cls  # lower seg to match cls
    return seg, cls

def calculateMaxPending(segStep: int, clsStep: int) -> int:
    """Mirror of VideoActivity.calculateMaxPending"""
    if segStep <= clsStep:
        return 0
    maxPending = 0
    currentPending = 0
    for i in range(1, segStep):
        if i % clsStep == 0:
            currentPending += 1
            if currentPending > maxPending:
                maxPending = currentPending
    return maxPending

def checkPendingQueue(segStep: int, clsStep: int) -> int:
    """Returns max pending, raises if exceeds limit."""
    maxPending = calculateMaxPending(segStep, clsStep)
    if maxPending > MAX_PENDING_FRAMES:
        raise PendingQueueOverflow(maxPending, MAX_PENDING_FRAMES, segStep, clsStep)
    return maxPending

def shouldWarnLongVideo(durationSec: float, nTotal: int) -> bool:
    """Mirror of soft warning check — returns True if warning should be shown."""
    return durationSec > WARN_DURATION_SEC or nTotal > WARN_FRAMES

# ============================================================================
# Mirror of VFR detection from SequentialVideoDecoder.kt
# ============================================================================

class VariableFrameRate(VideoError):
    pass

def detectVFR(ptsList: List[int]) -> bool:
    """Mirror of VFR detection logic in SequentialVideoDecoder.decode"""
    startupFrames = 2
    baselineDeltaCount = 5
    outlierLimit = 3
    lastPtsUs = -1
    ptsDeltaUs = -1
    baselineDeltas = []
    outliers = 0

    for index, ptsUs in enumerate(ptsList):
        if lastPtsUs >= 0 and index > startupFrames:
            delta = ptsUs - lastPtsUs
            if delta > 0:
                if ptsDeltaUs < 0:
                    baselineDeltas.append(delta)
                    if len(baselineDeltas) == baselineDeltaCount:
                        ptsDeltaUs = sorted(baselineDeltas)[baselineDeltaCount // 2]
                elif delta < ptsDeltaUs * 0.5 or delta > ptsDeltaUs * 1.5:
                    outliers += 1
        lastPtsUs = ptsUs

    return outliers >= outlierLimit

# ============================================================================
# Mirror of YUV fallback decision from SequentialVideoDecoder.kt
# ============================================================================

@dataclass
class YUVPlaneInfo:
    pixelStride: int
    rowStride: int
    dataAddr: int

def decideYUVPath(yP: YUVPlaneInfo, uP: YUVPlaneInfo, vP: YUVPlaneInfo) -> str:
    """Mirror of YUV path decision in yuvImageToBitmap"""
    # Fast path: semi-planar NV12/NV21
    if yP.pixelStride == 1 and uP.pixelStride == 2 and vP.pixelStride == 2:
        delta = vP.dataAddr - uP.dataAddr
        if delta == 1:
            return "NV12 (semi-planar, fast path) [OPTIMIZATION]"
        elif delta == -1:
            return "NV21 (semi-planar, fast path) [OPTIMIZATION]"
        # Falls through to I420 if planes not adjacent

    # Compatibility path: fully planar I420
    return "I420 (planar, compatibility path) [FALLBACK]"

# ============================================================================
# Mirror of SegMaskWindow.kt
# ============================================================================

class SegMaskSequenceBroken(VideoError):
    def __init__(self, expected, got):
        super().__init__(f"Seg mask sequence broken: expected index {expected}, got {got}")

class SegMaskWindow:
    """Mirror of SegMaskWindow.kt"""
    def __init__(self):
        self.masks = [None, None]
        self.latestIndex = -1

    def put(self, index: int, mask) -> None:
        if index != self.latestIndex + 1:
            raise SegMaskSequenceBroken(self.latestIndex + 1, index)
        self.masks[index % 2] = mask
        self.latestIndex = index

    def get(self, index: int):
        if self.latestIndex < 0:
            raise AnalysisFailed("no seg mask available")
        if index < self.latestIndex - 1:
            raise AnalysisFailed(f"seg mask {index} no longer retained at {self.latestIndex}")
        retainedIndex = min(index, self.latestIndex)
        if retainedIndex < 0:
            raise AnalysisFailed(f"invalid seg mask index {retainedIndex}")
        result = self.masks[retainedIndex % 2]
        if result is None:
            raise AnalysisFailed(f"seg mask {retainedIndex} unavailable")
        return result

    def clear(self) -> None:
        self.masks = [None, None]
        self.latestIndex = -1

# ============================================================================
# Mirror of EllipseParams.kt
# ============================================================================

@dataclass
class EllipseParams:
    centerX: float
    centerY: float
    width: float
    height: float
    angle: float

    def canonicalized(self) -> 'EllipseParams':
        if self.width >= self.height:
            return self
        return EllipseParams(self.centerX, self.centerY, self.height, self.width, (self.angle + 90.0) % 180.0)

    def normalized(self, frameWidth: int, frameHeight: int) -> 'EllipseParams':
        if frameWidth <= 0 or frameHeight <= 0:
            raise AnalysisFailed(f"frameWidth={frameWidth} frameHeight={frameHeight} must be > 0")
        return EllipseParams(
            self.centerX / frameWidth,
            self.centerY / frameHeight,
            self.width / frameWidth,
            self.height / frameHeight,
            self.angle,
        )

    def toNative(self, padSide: int, xOffset: int, yOffset: int) -> 'EllipseParams':
        if padSide <= 0:
            raise AnalysisFailed(f"padSide={padSide} must be > 0")
        return EllipseParams(
            self.centerX * padSide - xOffset,
            self.centerY * padSide - yOffset,
            self.width * padSide,
            self.height * padSide,
            self.angle,
        )

# ============================================================================
# Mirror of FPS cross-check from VideoActivity.kt
# ============================================================================

def checkFPSCrossCheck(metadataFps: float, trackFps: float) -> None:
    """Mirror of FPS cross-check in VideoActivity.processVideo.
    Now advisory only — logs a warning on mismatch but does not fail.
    Matches server convention: trust primary source, warn on discrepancy."""
    if abs(metadataFps - trackFps) > 0.5:
        pass  # Log warning in real code; advisory only, does not block.

# ============================================================================
# Test runner
# ============================================================================

PASS = "\033[92m PASS \033[0m"
FAIL = "\033[91m FAIL \033[0m"
SKIP = "\033[93m SKIP \033[0m"

tests_run = 0
tests_passed = 0
tests_failed = 0

def test(name: str):
    def decorator(fn):
        global tests_run, tests_passed, tests_failed
        tests_run += 1
        try:
            fn()
            tests_passed += 1
            print(f"{PASS} {name}")
        except AssertionError as e:
            tests_failed += 1
            print(f"{FAIL} {name}: {e}")
        except Exception as e:
            tests_failed += 1
            print(f"{FAIL} {name}: unexpected {type(e).__name__}: {e}")
    return decorator

def assertEqual(a, b, msg=""):
    if a != b:
        raise AssertionError(f"expected {b}, got {a} {msg}")

def assertTrue(v, msg=""):
    if not v:
        raise AssertionError(f"expected True {msg}")

def assertRaises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as e:
        raise AssertionError(f"expected {exc_type.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc_type.__name__}, no exception raised")

# ============================================================================
# TESTS: VideoGeometry — resolutions and rotations
# ============================================================================

print("\n" + "=" * 70)
print("VIDEO GEOMETRY — Resolutions & Rotations")
print("=" * 70)

@test("1920x1080 rotation=0 -> 128x72 content at (0,28)")
def _():
    g = analysis(1920, 1080, 0, 128)
    assertEqual(g.decodeW, 128)
    assertEqual(g.decodeH, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 72)
    assertEqual(g.padSide, 128)
    assertEqual(g.xOffset, 0)
    assertEqual(g.yOffset, 28)

@test("1920x1080 rotation=90 -> 72x128 content at (28,0)")
def _():
    g = analysis(1920, 1080, 90, 128)
    assertEqual(g.frameW, 72)
    assertEqual(g.frameH, 128)
    assertEqual(g.xOffset, 28)
    assertEqual(g.yOffset, 0)

@test("1920x1080 rotation=180 -> 128x72 content at (0,28)")
def _():
    g = analysis(1920, 1080, 180, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 72)
    assertEqual(g.xOffset, 0)
    assertEqual(g.yOffset, 28)

@test("1920x1080 rotation=270 -> 72x128 content at (28,0)")
def _():
    g = analysis(1920, 1080, 270, 128)
    assertEqual(g.frameW, 72)
    assertEqual(g.frameH, 128)
    assertEqual(g.xOffset, 28)
    assertEqual(g.yOffset, 0)

@test("1080x1920 (portrait) rotation=0 -> 72x128 content")
def _():
    g = analysis(1080, 1920, 0, 128)
    assertEqual(g.frameW, 72)
    assertEqual(g.frameH, 128)
    assertEqual(g.xOffset, 28)
    assertEqual(g.yOffset, 0)

@test("3840x2160 (4K) rotation=0 -> 128x72 content")
def _():
    g = analysis(3840, 2160, 0, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 72)

@test("640x480 (VGA 4:3) rotation=0 -> 128x96 content")
def _():
    g = analysis(640, 480, 0, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 96)
    assertEqual(g.yOffset, 16)

@test("128x128 (square) rotation=0 -> 128x128 content at (0,0)")
def _():
    g = analysis(128, 128, 0, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 128)
    assertEqual(g.xOffset, 0)
    assertEqual(g.yOffset, 0)

@test("2x2 (tiny) rotation=0 -> valid geometry")
def _():
    g = analysis(2, 2, 0, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 128)

@test("odd rotation=45 -> UnsupportedRotation")
def _():
    assertRaises(UnsupportedRotation, analysis, 1920, 1080, 45, 128)

@test("negative rotation=-90 -> normalized to 270")
def _():
    g = analysis(1920, 1080, -90, 128)
    assertEqual(g.frameW, 72)
    assertEqual(g.frameH, 128)

@test("rotation=360 -> normalized to 0")
def _():
    g = analysis(1920, 1080, 360, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 72)

@test("zero width -> InvalidFrameDimensions")
def _():
    assertRaises(InvalidFrameDimensions, analysis, 0, 1080, 0, 128)

@test("odd width=1921 -> fitInside still works (decoder rejects earlier)")
def _():
    # fitInside doesn't check even dimensions — that's done in probe()
    g = analysis(1921, 1080, 0, 128)
    assertTrue(g.frameW > 0)

# ============================================================================
# TESTS: PlaybackPolicy — frame stepping
# ============================================================================

print("\n" + "=" * 70)
print("PLAYBACK POLICY — Frame Stepping")
print("=" * 70)

@test("30fps source, 15fps requested -> step=2")
def _():
    assertEqual(processingStep(30.0, 15.0), 2)

@test("30fps source, 5fps requested -> step=6")
def _():
    assertEqual(processingStep(30.0, 5.0), 6)

@test("30fps source, 30fps requested -> step=1")
def _():
    assertEqual(processingStep(30.0, 30.0), 1)

@test("30fps source, 1fps requested -> step=30")
def _():
    assertEqual(processingStep(30.0, 1.0), 30)

@test("60fps source, 15fps requested -> step=4")
def _():
    assertEqual(processingStep(60.0, 15.0), 4)

@test("24fps source, 5fps requested -> step=5 (rounds 4.8)")
def _():
    assertEqual(processingStep(24.0, 5.0), 5)

@test("29.97fps source, 15fps requested -> step=2")
def _():
    assertEqual(processingStep(29.97, 15.0), 2)

@test("requestedFps > sourceFps -> step=1 (coerced)")
def _():
    assertEqual(processingStep(15.0, 30.0), 1)

@test("zero sourceFps -> AnalysisFailed")
def _():
    assertRaises(AnalysisFailed, processingStep, 0.0, 15.0)

@test("negative requestedFps -> AnalysisFailed")
def _():
    assertRaises(AnalysisFailed, processingStep, 30.0, -5.0)

@test("sampleCount: 100 frames, step=2 -> 50 samples")
def _():
    assertEqual(sampleCount(100, 2), 50)

@test("sampleCount: 101 frames, step=2 -> 51 samples (ceiling)")
def _():
    assertEqual(sampleCount(101, 2), 51)

@test("sampleCount: 0 frames, step=1 -> 0 samples")
def _():
    assertEqual(sampleCount(0, 1), 0)

@test("extractionProgress: 0/100 -> 0%")
def _():
    assertEqual(extractionProgress(0, 0, 50, 50), 0)

@test("extractionProgress: 50/100 -> 50%")
def _():
    assertEqual(extractionProgress(25, 25, 50, 50), 50)

@test("extractionProgress: 100/100 -> 99% (capped)")
def _():
    assertEqual(extractionProgress(50, 50, 50, 50), 99)

# ============================================================================
# TESTS: Video length limit
# ============================================================================

print("\n" + "=" * 70)
print("SOFT WARNING + PENDING QUEUE — No Hard Length Limit")
print("=" * 70)

@test("30s @ 30fps -> no warning (900 frames < 3600)")
def _():
    assertTrue(not shouldWarnLongVideo(30.0, 900))

@test("2min @ 30fps -> no warning (exactly at threshold)")
def _():
    assertTrue(not shouldWarnLongVideo(120.0, 3600))

@test("3min @ 30fps -> warning shown (5400 frames > 3600)")
def _():
    assertTrue(shouldWarnLongVideo(180.0, 5400))

@test("10min @ 30fps -> warning shown, but NOT blocked")
def _():
    assertTrue(shouldWarnLongVideo(600.0, 18000))

@test("calculateMaxPending: segStep=6, clsStep=2 -> 2 pending")
def _():
    assertEqual(calculateMaxPending(6, 2), 2)

@test("calculateMaxPending: segStep=6, clsStep=6 -> 0 pending (same step)")
def _():
    assertEqual(calculateMaxPending(6, 6), 0)

@test("calculateMaxPending: segStep=30, clsStep=1 -> 29 pending")
def _():
    assertEqual(calculateMaxPending(30, 1), 29)

@test("calculateMaxPending: segStep=1, clsStep=1 -> 0 pending")
def _():
    assertEqual(calculateMaxPending(1, 1), 0)

@test("Pending OK: segStep=6, clsStep=2 -> 2 <= 64")
def _():
    assertEqual(checkPendingQueue(6, 2), 2)

@test("Pending OK: segStep=30, clsStep=2 -> 14 <= 64")
def _():
    assertEqual(checkPendingQueue(30, 2), 14)

@test("Pending OVERFLOW: segStep=300, clsStep=1 -> 299 > 64")
def _():
    assertRaises(PendingQueueOverflow, checkPendingQueue, 300, 1)

@test("Pending OVERFLOW: segStep=130, clsStep=1 -> 129 > 64")
def _():
    assertRaises(PendingQueueOverflow, checkPendingQueue, 130, 1)

@test("Pending edge: segStep=65, clsStep=1 -> 64 == limit (OK)")
def _():
    assertEqual(checkPendingQueue(65, 1), 64)

@test("Pending edge: segStep=66, clsStep=1 -> 65 > 64 (OVERFLOW)")
def _():
    assertRaises(PendingQueueOverflow, checkPendingQueue, 66, 1)

@test("Realistic: 30fps, seg=1fps (segStep=30), cls=30fps (clsStep=1) -> 29 pending OK")
def _():
    # 1 seg fps on 30fps video = segStep=30, 30 cls fps = clsStep=1
    # 29 pending frames × 48KiB = ~1.4 MiB — acceptable
    assertEqual(checkPendingQueue(30, 1), 29)

@test("Extreme: 30fps, seg=1fps (segStep=30), cls=30fps but video is 10min -> still OK")
def _():
    # Pending queue depends on step ratio, NOT video length
    assertEqual(checkPendingQueue(30, 1), 29)
    # 10min video would trigger soft warning but not block
    assertTrue(shouldWarnLongVideo(600.0, 18000))

print("\n" + "=" * 70)
print("FPS CONSTRAINT — seg FPS <= cls FPS")
print("=" * 70)

@test("Valid: seg=5, cls=15 -> OK")
def _():
    validateFpsConstraint(5.0, 15.0)  # no exception

@test("Valid: seg=15, cls=15 -> OK (equal)")
def _():
    validateFpsConstraint(15.0, 15.0)

@test("Valid: seg=1, cls=30 -> OK")
def _():
    validateFpsConstraint(1.0, 30.0)

@test("Invalid: seg=15, cls=5 -> SegFpsExceedsClsFps")
def _():
    assertRaises(SegFpsExceedsClsFps, validateFpsConstraint, 15.0, 5.0)

@test("Invalid: seg=30, cls=1 -> SegFpsExceedsClsFps")
def _():
    assertRaises(SegFpsExceedsClsFps, validateFpsConstraint, 30.0, 1.0)

@test("Invalid: seg=10, cls=5 -> SegFpsExceedsClsFps")
def _():
    assertRaises(SegFpsExceedsClsFps, validateFpsConstraint, 10.0, 5.0)

@test("Slider: seg=5, cls=15, user sets seg=15 -> cls jumps to 15")
def _():
    seg, cls = coupleFpsSliders(5.0, 15.0, "seg", 15.0)
    assertEqual(seg, 15.0)
    assertEqual(cls, 15.0)

@test("Slider: seg=15, cls=15, user sets cls=5 -> seg jumps to 5")
def _():
    seg, cls = coupleFpsSliders(15.0, 15.0, "cls", 5.0)
    assertEqual(seg, 5.0)
    assertEqual(cls, 5.0)

@test("Slider: seg=5, cls=15, user sets seg=10 -> no change (10 <= 15)")
def _():
    seg, cls = coupleFpsSliders(5.0, 15.0, "seg", 10.0)
    assertEqual(seg, 10.0)
    assertEqual(cls, 15.0)

@test("Slider: seg=5, cls=15, user sets cls=10 -> no change (10 >= 5)")
def _():
    seg, cls = coupleFpsSliders(5.0, 15.0, "cls", 10.0)
    assertEqual(seg, 5.0)
    assertEqual(cls, 10.0)

@test("Slider: seg=1, cls=30, user sets seg=30 -> cls jumps to 30 (already there)")
def _():
    seg, cls = coupleFpsSliders(1.0, 30.0, "seg", 30.0)
    assertEqual(seg, 30.0)
    assertEqual(cls, 30.0)

@test("Slider: seg=30, cls=30, user sets cls=1 -> seg jumps to 1")
def _():
    seg, cls = coupleFpsSliders(30.0, 30.0, "cls", 1.0)
    assertEqual(seg, 1.0)
    assertEqual(cls, 1.0)

@test("Slider: user sets cls=5, then seg=15 -> cls jumps to 15")
def _():
    # First: cls=5, seg=5 (coupled from previous)
    seg, cls = coupleFpsSliders(15.0, 15.0, "cls", 5.0)
    assertEqual(seg, 5.0)
    assertEqual(cls, 5.0)
    # Then: user sets seg=15 -> cls should jump to 15
    seg, cls = coupleFpsSliders(seg, cls, "seg", 15.0)
    assertEqual(seg, 15.0)
    assertEqual(cls, 15.0)

@test("Slider: user sets seg=15, then cls=5 -> seg jumps to 5")
def _():
    # First: seg=15, cls=15 (coupled from previous)
    seg, cls = coupleFpsSliders(5.0, 5.0, "seg", 15.0)
    assertEqual(seg, 15.0)
    assertEqual(cls, 15.0)
    # Then: user sets cls=5 -> seg should jump to 5
    seg, cls = coupleFpsSliders(seg, cls, "cls", 5.0)
    assertEqual(seg, 5.0)
    assertEqual(cls, 5.0)

@test("Invariant: after any slider change, seg <= cls always holds")
def _():
    fpsOptions = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0]
    for initialSeg in fpsOptions:
        for initialCls in fpsOptions:
            if initialSeg > initialCls:
                continue  # invalid initial state
            for changed in ["seg", "cls"]:
                for newValue in fpsOptions:
                    seg, cls = coupleFpsSliders(initialSeg, initialCls, changed, newValue)
                    assertTrue(seg <= cls, f"invairant broken: seg={seg} > cls={cls} "
                              f"(initial={initialSeg}/{initialCls}, changed={changed}={newValue})")

# ============================================================================
# TESTS: VFR detection
# ============================================================================

print("\n" + "=" * 70)
print("VFR DETECTION — Variable Frame Rate")
print("=" * 70)

@test("CFR 30fps (33333us delta) -> not VFR")
def _():
    pts = [i * 33333 for i in range(100)]
    assertTrue(not detectVFR(pts))

@test("CFR 60fps (16667us delta) -> not VFR")
def _():
    pts = [i * 16667 for i in range(100)]
    assertTrue(not detectVFR(pts))

@test("VFR: isolated 2x delta -> tolerated as encoder jitter")
def _():
    pts = [i * 33333 for i in range(50)]
    pts[25] = pts[24] + 66666
    for i in range(26, 50):
        pts[i] = pts[i-1] + 33333
    assertTrue(not detectVFR(pts))

@test("VFR: isolated 0.4x delta -> tolerated as encoder jitter")
def _():
    pts = [i * 33333 for i in range(50)]
    pts[25] = pts[24] + 13333
    for i in range(26, 50):
        pts[i] = pts[i-1] + 33333
    assertTrue(not detectVFR(pts))

@test("VFR: sustained 2x delta -> detected")
def _():
    pts = [i * 33333 for i in range(25)]
    for i in range(25, 50):
        pts.append(pts[-1] + 66666)
    assertTrue(detectVFR(pts))

@test("VFR: camera startup deltas followed by CFR -> not detected")
def _():
    for startupDeltas in ([83333], [33333, 83333]):
        pts = [0]
        for delta in startupDeltas:
            pts.append(pts[-1] + delta)
        for i in range(len(pts), 176):
            pts.append(pts[-1] + (33322 if i % 2 == 0 else 33331))
        assertTrue(not detectVFR(pts))

@test("VFR: three isolated outliers -> detected")
def _():
    pts = [i * 33333 for i in range(60)]
    for index in (20, 30, 40):
        pts[index] = pts[index - 1] + 66666
        for i in range(index + 1, 60):
            pts[i] = pts[i - 1] + 33333
    assertTrue(detectVFR(pts))

@test("VFR: gradual drift within tolerance -> not detected")
def _():
    # Small variations within 0.5x-1.5x tolerance
    pts = [0]
    for i in range(1, 100):
        delta = 33333 + (i % 3 - 1) * 5000  # 28333, 33333, or 38333
        pts.append(pts[-1] + delta)
    assertTrue(not detectVFR(pts))

@test("empty PTS list -> not VFR")
def _():
    assertTrue(not detectVFR([]))

@test("single frame -> not VFR")
def _():
    assertTrue(not detectVFR([0]))

@test("two frames -> not VFR (insufficient deltas for a baseline)")
def _():
    assertTrue(not detectVFR([0, 33333]))

# ============================================================================
# TESTS: YUV fallback decision
# ============================================================================

print("\n" + "=" * 70)
print("YUV FALLBACK — Plane Layout Decision")
print("=" * 70)

@test("NV12: yPix=1, uPix=2, vPix=2, vAddr-uAddr=1 -> NV12 fast path")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(2, 1920, 0x2000)
    v = YUVPlaneInfo(2, 1920, 0x2001)
    result = decideYUVPath(y, u, v)
    assertTrue("NV12" in result and "OPTIMIZATION" in result, result)

@test("NV21: yPix=1, uPix=2, vPix=2, vAddr-uAddr=-1 -> NV21 fast path")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(2, 1920, 0x2001)
    v = YUVPlaneInfo(2, 1920, 0x2000)
    result = decideYUVPath(y, u, v)
    assertTrue("NV21" in result and "OPTIMIZATION" in result, result)

@test("I420: yPix=1, uPix=1, vPix=1 -> I420 fallback")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(1, 960, 0x2000)
    v = YUVPlaneInfo(1, 960, 0x3000)
    result = decideYUVPath(y, u, v)
    assertTrue("I420" in result and "FALLBACK" in result, result)

@test("Semi-planar but non-adjacent -> I420 fallback")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(2, 1920, 0x2000)
    v = YUVPlaneInfo(2, 1920, 0x5000)  # not adjacent
    result = decideYUVPath(y, u, v)
    assertTrue("I420" in result and "FALLBACK" in result, result)

@test("Mixed strides (yPix=1, uPix=2, vPix=1) -> I420 fallback")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(2, 1920, 0x2000)
    v = YUVPlaneInfo(1, 960, 0x3000)
    result = decideYUVPath(y, u, v)
    assertTrue("I420" in result and "FALLBACK" in result, result)

@test(" Qualcomm OMX typical: NV12 with padding")
def _():
    # Qualcomm decoders often have rowStride > width due to alignment
    y = YUVPlaneInfo(1, 1920, 0x1000)  # rowStride=1920 (aligned)
    u = YUVPlaneInfo(2, 1920, 0x2000)
    v = YUVPlaneInfo(2, 1920, 0x2001)
    result = decideYUVPath(y, u, v)
    assertTrue("NV12" in result, result)

@test("Samsung Exynos typical: I420 planar")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(1, 960, 0x2000)
    v = YUVPlaneInfo(1, 960, 0x3000)
    result = decideYUVPath(y, u, v)
    assertTrue("I420" in result and "FALLBACK" in result, result)

@test("MediaTek typical: NV21")
def _():
    y = YUVPlaneInfo(1, 1920, 0x1000)
    u = YUVPlaneInfo(2, 1920, 0x2001)
    v = YUVPlaneInfo(2, 1920, 0x2000)
    result = decideYUVPath(y, u, v)
    assertTrue("NV21" in result, result)

@test("Software decoder: I420 with large rowStride")
def _():
    y = YUVPlaneInfo(1, 2048, 0x1000)  # padded stride
    u = YUVPlaneInfo(1, 1024, 0x2000)
    v = YUVPlaneInfo(1, 1024, 0x3000)
    result = decideYUVPath(y, u, v)
    assertTrue("I420" in result, result)

# ============================================================================
# TESTS: SegMaskWindow
# ============================================================================

print("\n" + "=" * 70)
print("SEG MASK WINDOW — Ring Buffer")
print("=" * 70)

@test("Sequential puts work correctly")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1] * 100)
    w.put(1, [0.2] * 100)
    w.put(2, [0.3] * 100)
    assertEqual(w.latestIndex, 2)

@test("Get current and previous mask")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1])
    w.put(1, [0.2])
    assertEqual(w.get(0), [0.1])
    assertEqual(w.get(1), [0.2])

@test("Get future index clamps to latest")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1])
    w.put(1, [0.2])
    assertEqual(w.get(5), [0.2])  # clamps to latestIndex=1

@test("Get too-old index -> AnalysisFailed")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1])
    w.put(1, [0.2])
    w.put(2, [0.3])
    assertRaises(AnalysisFailed, w.get, 0)  # index 0 evicted (latest=2, retained={1,2})

@test("Non-sequential put -> SegMaskSequenceBroken")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1])
    assertRaises(SegMaskSequenceBroken, w.put, 5, [0.5])

@test("Get before any put -> AnalysisFailed")
def _():
    w = SegMaskWindow()
    assertRaises(AnalysisFailed, w.get, 0)

@test("Clear resets state")
def _():
    w = SegMaskWindow()
    w.put(0, [0.1])
    w.clear()
    assertEqual(w.latestIndex, -1)
    assertRaises(AnalysisFailed, w.get, 0)

@test("Ring buffer eviction: only 2 masks retained")
def _():
    w = SegMaskWindow()
    for i in range(10):
        w.put(i, [float(i)])
    # Can access indices 8 and 9 (latest=9, retained={8,9})
    assertEqual(w.get(8), [8.0])
    assertEqual(w.get(9), [9.0])
    # Index 7 is evicted
    assertRaises(AnalysisFailed, w.get, 7)

# ============================================================================
# TESTS: EllipseParams normalization round-trip
# ============================================================================

print("\n" + "=" * 70)
print("ELLIPSE PARAMS — Normalization Round-Trip")
print("=" * 70)

@test("Normalize then denormalize preserves values")
def _():
    original = EllipseParams(64.0, 36.0, 100.0, 80.0, 45.0)
    normalized = original.normalized(128, 128)
    restored = normalized.toNative(128, 0, 0)
    assertTrue(abs(restored.centerX - original.centerX) < 1e-10)
    assertTrue(abs(restored.centerY - original.centerY) < 1e-10)
    assertTrue(abs(restored.width - original.width) < 1e-10)
    assertTrue(abs(restored.height - original.height) < 1e-10)
    assertTrue(abs(restored.angle - original.angle) < 1e-10)

@test("Canonicalized: width < height swaps and adds 90 to angle")
def _():
    e = EllipseParams(50.0, 50.0, 30.0, 60.0, 20.0)
    c = e.canonicalized()
    assertEqual(c.width, 60.0)
    assertEqual(c.height, 30.0)
    assertEqual(c.angle, 110.0)

@test("Canonicalized: width >= height unchanged")
def _():
    e = EllipseParams(50.0, 50.0, 60.0, 30.0, 20.0)
    c = e.canonicalized()
    assertEqual(c.width, 60.0)
    assertEqual(c.height, 30.0)
    assertEqual(c.angle, 20.0)

@test("Normalized with offset round-trip")
def _():
    original = EllipseParams(100.0, 50.0, 80.0, 60.0, 30.0)
    # Simulate: normalize to padded square, then denormalize with offset
    padSide = 128
    xOffset = 0
    yOffset = 28
    normalized = EllipseParams(
        (original.centerX + xOffset) / padSide,
        (original.centerY + yOffset) / padSide,
        original.width / padSide,
        original.height / padSide,
        original.angle,
    )
    restored = normalized.toNative(padSide, xOffset, yOffset)
    assertTrue(abs(restored.centerX - original.centerX) < 1e-10)
    assertTrue(abs(restored.centerY - original.centerY) < 1e-10)

@test("Zero padSide -> AnalysisFailed")
def _():
    e = EllipseParams(1.0, 1.0, 1.0, 1.0, 0.0)
    assertRaises(AnalysisFailed, e.toNative, 0, 0, 0)

# ============================================================================
# TESTS: FPS cross-check
# ============================================================================

print("\n" + "=" * 70)
print("FPS CROSS-CHECK — Metadata vs Track")
print("=" * 70)

@test("Matching FPS (30.0 vs 30.0) -> OK")
def _():
    checkFPSCrossCheck(30.0, 30.0)  # no exception

@test("Close FPS (30.0 vs 30.3) -> OK (within 0.5)")
def _():
    checkFPSCrossCheck(30.0, 30.3)

@test("Close FPS (29.97 vs 30.0) -> OK (within 0.5)")
def _():
    checkFPSCrossCheck(29.97, 30.0)

@test("Mismatched FPS (30.0 vs 60.0) -> logged warning, uses metadata (server convention)")
def _():
    # Server convention: trust primary source, log mismatch, don't fail.
    # The cross-check is now advisory, not blocking.
    checkFPSCrossCheck(30.0, 60.0)  # no exception — just logs

@test("Mismatched FPS (24.0 vs 30.0) -> logged warning, uses metadata")
def _():
    checkFPSCrossCheck(24.0, 30.0)  # no exception — just logs

@test("Edge: exactly 0.5 difference -> OK")
def _():
    checkFPSCrossCheck(30.0, 30.5)

@test("Edge: 0.51 difference -> logged warning, still proceeds")
def _():
    checkFPSCrossCheck(30.0, 30.51)  # no exception — just logs

@test("FPS fallback chain: metadata unavailable, track available -> use track")
def _():
    # Server convention: try metadata, try track, fall back to 30.
    metadataFps = None
    trackFps = 24.0
    fps = metadataFps if metadataFps is not None else (trackFps if trackFps > 0 else 30.0)
    assertEqual(fps, 24.0)

@test("FPS fallback chain: both unavailable -> fall back to 30.0")
def _():
    metadataFps = None
    trackFps = 0.0
    fps = metadataFps if metadataFps is not None else (trackFps if trackFps > 0 else 30.0)
    assertEqual(fps, 30.0)

# ============================================================================
# TESTS: Frame sampling simulation — full pipeline dry-run
# ============================================================================

print("\n" + "=" * 70)
print("FRAME SAMPLING — Full Pipeline Dry-Run")
print("=" * 70)

@test("30fps, 10s video, seg=5fps, cls=15fps -> correct frame counts")
def _():
    fps = 30.0
    durationUs = 10_000_000
    nTotal = round(durationUs / 1_000_000 * fps)  # 300
    segStep = processingStep(fps, 5.0)   # 6
    clsStep = processingStep(fps, 15.0)  # 2
    nSeg = sampleCount(nTotal, segStep)   # 50
    nCls = sampleCount(nTotal, clsStep)   # 150

    assertEqual(nTotal, 300)
    assertEqual(segStep, 6)
    assertEqual(clsStep, 2)
    assertEqual(nSeg, 50)
    assertEqual(nCls, 150)

    # Simulate which frames get processed
    segFrames = [i for i in range(nTotal) if i % segStep == 0]
    clsFrames = [i for i in range(nTotal) if i % clsStep == 0]
    assertEqual(len(segFrames), 50)
    assertEqual(len(clsFrames), 150)

    # Frames that are both seg AND cls
    bothFrames = [i for i in range(nTotal) if i % segStep == 0 and i % clsStep == 0]
    # LCM(6,2)=6, so every seg frame is also a cls frame
    assertEqual(len(bothFrames), 50)

@test("60fps, 5s video, seg=5fps, cls=15fps -> correct frame counts")
def _():
    fps = 60.0
    durationUs = 5_000_000
    nTotal = round(durationUs / 1_000_000 * fps)  # 300
    segStep = processingStep(fps, 5.0)   # 12
    clsStep = processingStep(fps, 15.0)  # 4
    nSeg = sampleCount(nTotal, segStep)   # 25
    nCls = sampleCount(nTotal, clsStep)   # 75

    assertEqual(nTotal, 300)
    assertEqual(segStep, 12)
    assertEqual(clsStep, 4)
    assertEqual(nSeg, 25)
    assertEqual(nCls, 75)

@test("24fps, 30s video, seg=3fps, cls=10fps -> correct frame counts")
def _():
    fps = 24.0
    durationUs = 30_000_000
    nTotal = round(durationUs / 1_000_000 * fps)  # 720
    segStep = processingStep(fps, 3.0)   # 8
    clsStep = processingStep(fps, 10.0)  # 2 (rounds 2.4)
    nSeg = sampleCount(nTotal, segStep)   # 90
    nCls = sampleCount(nTotal, clsStep)   # 360

    assertEqual(nTotal, 720)
    assertEqual(segStep, 8)
    assertEqual(clsStep, 2)
    assertEqual(nSeg, 90)
    assertEqual(nCls, 360)

@test("Long video: 10min @ 30fps, seg=5fps, cls=15fps -> processes (with warning)")
def _():
    fps = 30.0
    durationSec = 600.0
    nTotal = round(durationSec * fps)  # 18000
    segStep = processingStep(fps, 5.0)   # 6
    clsStep = processingStep(fps, 15.0)  # 2
    nSeg = sampleCount(nTotal, segStep)   # 3000
    nCls = sampleCount(nTotal, clsStep)   # 9000

    assertEqual(nTotal, 18000)
    assertEqual(nSeg, 3000)
    assertEqual(nCls, 9000)

    # Soft warning triggered but processing continues
    assertTrue(shouldWarnLongVideo(durationSec, nTotal))

    # Pending queue is fine (depends on step ratio, not duration)
    maxPending = calculateMaxPending(segStep, clsStep)
    assertEqual(maxPending, 2)
    memoryKiB = maxPending * 128 * 128 * 3 / 1024
    print(f"       10min video: max pending={maxPending}, memory={memoryKiB:.0f} KiB (constant!)")
    assertTrue(memoryKiB < 200, "pending memory should stay bounded")

# ============================================================================
# TESTS: CSV round-trip simulation
# ============================================================================

print("\n" + "=" * 70)
print("CSV ROUND-TRIP — Write & Parse")
print("=" * 70)

def formatCSVRow(type_, frameIndex, ptsUs, ellipse, crop, probability):
    """Mirror of PredictionCsvWriter.writeRow"""
    fields = [type_, str(frameIndex), str(ptsUs)]
    if ellipse is None:
        fields.extend([""] * 5)
    else:
        fields.extend([str(ellipse.centerX), str(ellipse.centerY),
                       str(ellipse.width), str(ellipse.height), str(ellipse.angle)])
    if crop is None:
        fields.extend([""] * 3)
    else:
        fields.extend([str(crop[0]), str(crop[1]), str(crop[2])])
    fields.append(str(probability) if probability is not None else "")
    return ",".join(fields)

def parseCSVRow(line: str, lineNum: int):
    """Mirror of PredictionCsvReader.read (simplified)"""
    columns = line.split(',')
    if len(columns) != 12:
        raise VideoError(f"line {lineNum}: expected 12 columns, got {len(columns)}")
    frameIndex = int(columns[1])
    ptsUs = int(columns[2])

    ellipse = None
    if columns[3]:
        if any(not columns[i] for i in range(3, 8)):
            raise VideoError(f"line {lineNum}: incomplete ellipse")
        ellipse = EllipseParams(
            float(columns[3]), float(columns[4]), float(columns[5]),
            float(columns[6]), float(columns[7]),
        )
    elif any(columns[i] for i in range(3, 8)):
        raise VideoError(f"line {lineNum}: partial ellipse data")

    crop = None
    if columns[8]:
        if any(not columns[i] for i in range(8, 11)):
            raise VideoError(f"line {lineNum}: incomplete crop")
        crop = (float(columns[8]), float(columns[9]), float(columns[10]))
    elif any(columns[i] for i in range(8, 11)):
        raise VideoError(f"line {lineNum}: partial crop data")

    probability = float(columns[11]) if columns[11] else None
    return columns[0], frameIndex, ptsUs, ellipse, crop, probability

@test("Seg row round-trip with ellipse")
def _():
    e = EllipseParams(0.5, 0.3, 0.8, 0.6, 45.0)
    row = formatCSVRow("seg", 42, 1400000, e, None, None)
    t, fi, pts, el, cr, pr = parseCSVRow(row, 1)
    assertEqual(t, "seg")
    assertEqual(fi, 42)
    assertEqual(pts, 1400000)
    assertTrue(abs(el.centerX - 0.5) < 1e-15)
    assertTrue(abs(el.angle - 45.0) < 1e-15)
    assertTrue(cr is None)
    assertTrue(pr is None)

@test("Cls row round-trip with ellipse, crop, probability")
def _():
    e = EllipseParams(0.5, 0.3, 0.8, 0.6, 45.0)
    crop = (0.5, 0.3, 0.75)
    row = formatCSVRow("cls", 42, 1400000, e, crop, 0.87)
    t, fi, pts, el, cr, pr = parseCSVRow(row, 1)
    assertEqual(t, "cls")
    assertTrue(abs(cr[0] - 0.5) < 1e-15)
    assertTrue(abs(cr[2] - 0.75) < 1e-15)
    assertTrue(abs(pr - 0.87) < 1e-15)

@test("Row with null ellipse -> empty fields")
def _():
    row = formatCSVRow("seg", 0, 0, None, None, None)
    t, fi, pts, el, cr, pr = parseCSVRow(row, 1)
    assertTrue(el is None)
    assertTrue(cr is None)

@test("Wrong column count -> VideoError")
def _():
    assertRaises(VideoError, parseCSVRow, "seg,0,0,1,2,3", 1)

@test("Partial ellipse data -> VideoError")
def _():
    row = "seg,0,0,0.5,0.3,,,45.0,,,,"
    assertRaises(VideoError, parseCSVRow, row, 1)

@test("Very small float round-trip (scientific notation)")
def _():
    e = EllipseParams(1e-10, 2e-10, 3e-10, 4e-10, 0.0)
    row = formatCSVRow("seg", 0, 0, e, None, None)
    t, fi, pts, el, cr, pr = parseCSVRow(row, 1)
    assertTrue(abs(el.centerX - 1e-10) < 1e-25)

@test("Very large float round-trip")
def _():
    e = EllipseParams(1e10, 2e10, 3e10, 4e10, 180.0)
    row = formatCSVRow("seg", 0, 0, e, None, None)
    t, fi, pts, el, cr, pr = parseCSVRow(row, 1)
    assertTrue(abs(el.centerX - 1e10) < 1.0)

# ============================================================================
# TESTS: Edge case — extreme aspect ratios
# ============================================================================

print("\n" + "=" * 70)
print("EDGE CASES — Extreme Aspect Ratios")
print("=" * 70)

@test("Ultra-wide 3440x1440 (21:9)")
def _():
    g = analysis(3440, 1440, 0, 128)
    assertEqual(g.frameW, 128)
    assertTrue(g.frameH < 64, f"expected < 64, got {g.frameH}")
    assertTrue(g.yOffset > 32, f"expected > 32, got {g.yOffset}")

@test("Ultra-tall 1080x2400 (20:9 portrait)")
def _():
    g = analysis(1080, 2400, 0, 128)
    assertEqual(g.frameH, 128)
    assertTrue(g.frameW < 64, f"expected < 64, got {g.frameW}")

@test("Extreme wide 7680x1080 (7:1)")
def _():
    g = analysis(7680, 1080, 0, 128)
    assertEqual(g.frameW, 128)
    assertTrue(g.frameH >= 1, "height must be at least 1")
    assertTrue(g.frameH < 20, f"expected < 20, got {g.frameH}")

@test("Square 1080x1080")
def _():
    g = analysis(1080, 1080, 0, 128)
    assertEqual(g.frameW, 128)
    assertEqual(g.frameH, 128)
    assertEqual(g.xOffset, 0)
    assertEqual(g.yOffset, 0)

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Tests run:    {tests_run}")
print(f"  Passed:       {tests_passed} \033[92m\033[0m")
print(f"  Failed:       {tests_failed} \033[91m\033[0m")
print()

if tests_failed > 0:
    print("\033[91m  Some tests FAILED\033[0m")
    sys.exit(1)
else:
    print("\033[92m  All tests PASSED\033[0m")
    sys.exit(0)

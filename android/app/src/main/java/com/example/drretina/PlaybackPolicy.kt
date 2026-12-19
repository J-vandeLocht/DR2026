package com.example.drretina

import kotlin.math.roundToInt

internal object PlaybackPolicy {
    fun informativeIndices(probabilities: List<Float>, threshold: Float): List<Int> =
        probabilities.mapIndexedNotNull { index, probability ->
            if (probability >= threshold) index else null
        }

    fun processingFpsEnabled(busy: Boolean, hasResult: Boolean): Boolean = !busy && !hasResult

    fun thresholdEnabled(busy: Boolean, hasResult: Boolean): Boolean = !busy || hasResult

    fun processingStep(sourceFps: Float, requestedFps: Float): Int {
        require(sourceFps.isFinite() && sourceFps > 0f)
        require(requestedFps.isFinite() && requestedFps > 0f)
        return (sourceFps / requestedFps).roundToInt().coerceAtLeast(1)
    }

    fun sampleCount(totalFrames: Int, step: Int): Int {
        require(totalFrames >= 0 && step > 0)
        return ((totalFrames.toLong() + step - 1L) / step).toInt()
    }

    fun extractionProgress(
        completedSeg: Int,
        completedCls: Int,
        expectedSeg: Int,
        expectedCls: Int,
    ): Int {
        require(completedSeg >= 0 && completedCls >= 0 && expectedSeg >= 0 && expectedCls >= 0)
        val expectedTotal = expectedSeg.toLong() + expectedCls.toLong()
        require(expectedTotal > 0)
        val completedTotal = completedSeg.toLong() + completedCls.toLong()
        return (100L * completedTotal / expectedTotal).coerceIn(0L, 99L).toInt()
    }

    fun interpolateEllipse(
        first: EllipseParams?,
        second: EllipseParams?,
        fraction: Float,
    ): EllipseParams? {
        val f = fraction.toDouble().coerceIn(0.0, 1.0)
        if (first == null && second == null) return null
        if (first == null) {
            val current = second!!
            return current.copy(width = current.width * f, height = current.height * f)
        }
        if (second == null) {
            return first.copy(width = first.width * (1.0 - f), height = first.height * (1.0 - f))
        }
        if (f == 0.0) return first
        if (f == 1.0) return second
        val angleDelta = Math.IEEEremainder(second.angle - first.angle, 180.0)
        return EllipseParams(
            first.centerX + f * (second.centerX - first.centerX),
            first.centerY + f * (second.centerY - first.centerY),
            first.width + f * (second.width - first.width),
            first.height + f * (second.height - first.height),
            first.angle + f * angleDelta,
        )
    }
}

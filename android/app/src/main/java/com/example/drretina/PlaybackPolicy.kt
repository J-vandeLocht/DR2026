package com.example.drretina

import kotlin.math.roundToInt

internal object PlaybackPolicy {
    fun informativeIndices(probabilities: List<Float>, threshold: Float): List<Int> =
        probabilities.mapIndexedNotNull { index, probability ->
            if (probability >= threshold) index else null
        }

    fun processingFpsEnabled(busy: Boolean, hasResult: Boolean): Boolean = !busy && !hasResult

    fun playbackParametersEnabled(busy: Boolean, hasResult: Boolean): Boolean = !busy || hasResult

    fun playbackHeight(storageW: Int, storageH: Int, playbackW: Int): Int {
        require(storageW > 0 && storageH > 0 && playbackW > 0)
        return (storageH * playbackW.toDouble() / storageW).roundToInt().coerceAtLeast(1)
    }

    fun jpegSampleSize(sourceW: Int, sourceH: Int, targetW: Int, targetH: Int): Int {
        require(sourceW > 0 && sourceH > 0 && targetW > 0 && targetH > 0)
        val sampleLimit = maxOf(1, minOf(sourceW / targetW, sourceH / targetH))
        var sampleSize = 1
        while (sampleSize * 2 <= sampleLimit) sampleSize *= 2
        return sampleSize
    }
}

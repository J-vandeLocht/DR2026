package com.example.drretina

internal class SegMaskWindow {
    private val masks = arrayOfNulls<FloatArray>(2)

    var latestIndex: Int = -1
        private set

    fun put(index: Int, mask: FloatArray) {
        if (index != latestIndex + 1) {
            throw VideoError.SegMaskSequenceBroken(latestIndex + 1, index)
        }
        masks[index % 2] = mask
        latestIndex = index
    }

    fun get(index: Int): FloatArray {
        if (latestIndex < 0) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("no seg mask is available (latestIndex=-1)")
            )
        }
        if (index < latestIndex - 1) {
            throw VideoError.AnalysisFailed(
                IllegalStateException(
                    "seg mask $index is no longer retained at index $latestIndex"
                )
            )
        }
        val retainedIndex = index.coerceAtMost(latestIndex)
        if (retainedIndex < 0) {
            throw VideoError.AnalysisFailed(
                IllegalStateException("invalid seg mask index $retainedIndex")
            )
        }
        return masks[retainedIndex % 2]
            ?: throw VideoError.AnalysisFailed(
                IllegalStateException("seg mask $retainedIndex is unavailable")
            )
    }

    fun clear() {
        masks.fill(null)
        latestIndex = -1
    }
}

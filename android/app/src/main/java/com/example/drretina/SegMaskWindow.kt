package com.example.drretina

internal class SegMaskWindow {
    private val masks = arrayOfNulls<FloatArray>(2)

    var latestIndex: Int = -1
        private set

    fun put(index: Int, mask: FloatArray) {
        require(index == latestIndex + 1) {
            "expected seg index ${latestIndex + 1}, got $index"
        }
        masks[index % 2] = mask
        latestIndex = index
    }

    fun get(index: Int): FloatArray {
        require(latestIndex >= 0) { "no seg mask is available" }
        require(index >= latestIndex - 1) {
            "seg mask $index is no longer retained at index $latestIndex"
        }
        val retainedIndex = index.coerceAtMost(latestIndex)
        require(retainedIndex >= 0) { "invalid seg mask index $index" }
        return masks[retainedIndex % 2]
            ?: throw IllegalStateException("seg mask $retainedIndex is unavailable")
    }

    fun clear() {
        masks.fill(null)
        latestIndex = -1
    }
}

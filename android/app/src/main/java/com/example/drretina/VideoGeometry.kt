package com.example.drretina

import kotlin.math.roundToInt

internal data class AnalysisGeometry(
    val decodeW: Int,
    val decodeH: Int,
    val frameW: Int,
    val frameH: Int,
    val padSide: Int,
    val xOffset: Int,
    val yOffset: Int,
)

internal data class ContentGeometry(
    val width: Int,
    val height: Int,
    val xOffset: Int,
    val yOffset: Int,
)

internal object VideoGeometry {
    fun fitInside(
        sourceWidth: Int,
        sourceHeight: Int,
        targetWidth: Int,
        targetHeight: Int,
    ): ContentGeometry {
        if (sourceWidth <= 0 || sourceHeight <= 0 || targetWidth <= 0 || targetHeight <= 0) {
            throw VideoError.InvalidFrameDimensions(sourceWidth, sourceHeight)
        }
        val scale = minOf(
            targetWidth.toDouble() / sourceWidth,
            targetHeight.toDouble() / sourceHeight,
        )
        val width = (sourceWidth * scale).roundToInt().coerceAtLeast(1)
        val height = (sourceHeight * scale).roundToInt().coerceAtLeast(1)
        val xOffset = (targetWidth - width) / 2
        val yOffset = (targetHeight - height) / 2
        if (width > targetWidth || height > targetHeight) {
            throw VideoError.AnalysisFailed(
                IllegalStateException(
                    "fitInside produced ${width}x$height which exceeds target ${targetWidth}x$targetHeight"
                )
            )
        }
        return ContentGeometry(width, height, xOffset, yOffset)
    }

    fun analysis(
        codedWidth: Int,
        codedHeight: Int,
        rotation: Int,
        modelSize: Int,
    ): AnalysisGeometry {
        if (codedWidth <= 0 || codedHeight <= 0 || modelSize <= 0) {
            throw VideoError.InvalidFrameDimensions(codedWidth, codedHeight)
        }
        val normalizedRotation = ((rotation % 360) + 360) % 360
        if (normalizedRotation % 90 != 0) {
            throw VideoError.UnsupportedRotation(rotation)
        }
        val decoded = fitInside(codedWidth, codedHeight, modelSize, modelSize)
        val content = when (normalizedRotation) {
            90 -> ContentGeometry(
                decoded.height,
                decoded.width,
                modelSize - decoded.yOffset - decoded.height,
                decoded.xOffset,
            )
            180 -> ContentGeometry(
                decoded.width,
                decoded.height,
                modelSize - decoded.xOffset - decoded.width,
                modelSize - decoded.yOffset - decoded.height,
            )
            270 -> ContentGeometry(
                decoded.height,
                decoded.width,
                decoded.yOffset,
                modelSize - decoded.xOffset - decoded.width,
            )
            else -> decoded
        }
        return AnalysisGeometry(
            modelSize,
            modelSize,
            content.width,
            content.height,
            modelSize,
            content.xOffset,
            content.yOffset,
        )
    }
}

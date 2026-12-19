package com.example.drretina

data class EllipseParams(
    val centerX: Double,
    val centerY: Double,
    val width: Double,
    val height: Double,
    val angle: Double,
) {
    fun canonicalized(): EllipseParams {
        if (width >= height) return this
        return EllipseParams(centerX, centerY, height, width, (angle + 90.0) % 180.0)
    }

    fun normalized(frameWidth: Int, frameHeight: Int): EllipseParams {
        require(frameWidth > 0 && frameHeight > 0)
        return EllipseParams(
            centerX / frameWidth,
            centerY / frameHeight,
            width / frameWidth,
            height / frameHeight,
            angle,
        )
    }

    fun normalizedToPadded(padSide: Int, xOffset: Int, yOffset: Int): EllipseParams {
        require(padSide > 0)
        return EllipseParams(
            (centerX + xOffset) / padSide,
            (centerY + yOffset) / padSide,
            width / padSide,
            height / padSide,
            angle,
        )
    }

    fun toNative(padSide: Int, xOffset: Int, yOffset: Int): EllipseParams {
        require(padSide > 0)
        return EllipseParams(
            centerX * padSide - xOffset,
            centerY * padSide - yOffset,
            width * padSide,
            height * padSide,
            angle,
        )
    }
}

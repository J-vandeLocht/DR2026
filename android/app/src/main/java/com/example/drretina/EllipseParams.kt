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
}

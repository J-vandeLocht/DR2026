package com.example.drretina

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

internal data class PlaybackFrame(
    val original: Bitmap,
    val crop: Bitmap?,
)

internal class PlaybackFrameRenderer(
    private val frameWidth: Int,
    private val frameHeight: Int,
    private val padSide: Int,
    private val xOffset: Int,
    private val yOffset: Int,
    private val size: Int,
    color: Int,
) {
    private val scale = size.toDouble() / padSide
    private val contentWidth = (frameWidth * scale).roundToInt().coerceAtLeast(1)
    private val contentHeight = (frameHeight * scale).roundToInt().coerceAtLeast(1)
    private val contentX = (xOffset * scale).roundToInt()
    private val contentY = (yOffset * scale).roundToInt()
    private val contentRect = Rect(
        contentX,
        contentY,
        contentX + contentWidth,
        contentY + contentHeight,
    )
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val overlayPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        alpha = (0.55 * 255).roundToInt()
        style = Paint.Style.FILL
    }
    private val originalCanvas = Canvas()
    private var originalOutput: Bitmap? = null

    init {
        if (frameWidth <= 0 || frameHeight <= 0 || padSide <= 0 || size <= 0) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException(
                    "Invalid renderer geometry: frame=${frameWidth}x$frameHeight " +
                        "padSide=$padSide size=$size"
                )
            )
        }
        if (contentX < 0 || contentY < 0) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException("Negative content offset: ($contentX, $contentY)")
            )
        }
        if (contentX + contentWidth > size || contentY + contentHeight > size) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException(
                    "Content rect (${contentX},${contentY},${contentX + contentWidth},${contentY + contentHeight}) " +
                        "exceeds output size $size"
                )
            )
        }
        val output = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        originalOutput = output
        originalCanvas.setBitmap(output)
    }

    fun render(
        original: Bitmap,
        first: EllipseParams?,
        second: EllipseParams?,
        fraction: Float,
        cls: ClsPrediction?,
    ): PlaybackFrame {
        if (original.width != frameWidth || original.height != frameHeight) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException(
                    "Render input ${original.width}x${original.height} != " +
                        "expected ${frameWidth}x$frameHeight"
                )
            )
        }
        val output = originalOutput!!
        originalCanvas.drawColor(Color.BLACK)
        originalCanvas.drawBitmap(original, null, contentRect, bitmapPaint)

        val ellipse = PlaybackPolicy.interpolateEllipse(first, second, fraction)
        if (ellipse != null) {
            val centerX = (ellipse.centerX * size).toFloat()
            val centerY = (ellipse.centerY * size).toFloat()
            val radiusX = (ellipse.width * size / 2.0).toFloat()
            val radiusY = (ellipse.height * size / 2.0).toFloat()
            if (radiusX > 0f && radiusY > 0f) {
                originalCanvas.save()
                originalCanvas.rotate(ellipse.angle.toFloat(), centerX, centerY)
                originalCanvas.drawOval(
                    RectF(
                        centerX - radiusX,
                        centerY - radiusY,
                        centerX + radiusX,
                        centerY + radiusY,
                    ),
                    overlayPaint,
                )
                originalCanvas.restore()
            }
        }
        return PlaybackFrame(output, if (cls == null) null else renderCrop(original, cls))
    }

    private fun renderCrop(original: Bitmap, prediction: ClsPrediction): Bitmap {
        val ellipse = prediction.ellipse
        val crop = prediction.crop
        if (ellipse == null || crop == null) return blackBitmap()
        val nativeEllipse = ellipse.toNative(padSide, xOffset, yOffset)
        if (nativeEllipse.width <= 0.0 || nativeEllipse.height <= 0.0) return blackBitmap()
        val pixelCrop = crop.toNative(padSide, xOffset, yOffset)
        val half = pixelCrop.size / 2
        val cropX = (pixelCrop.centerX - half).toInt()
        val cropY = (pixelCrop.centerY - half).toInt()
        val cropScale = size.toDouble() / pixelCrop.size
        val output = blackBitmap()
        val canvas = Canvas(output)
        canvas.clipPath(rotatedEllipsePath(nativeEllipse, cropX, cropY, cropScale))
        val destination = RectF(
            (-cropX * cropScale).toFloat(),
            (-cropY * cropScale).toFloat(),
            ((frameWidth - cropX) * cropScale).toFloat(),
            ((frameHeight - cropY) * cropScale).toFloat(),
        )
        canvas.drawBitmap(original, null, destination, bitmapPaint)
        return output
    }

    private fun rotatedEllipsePath(
        ellipse: EllipseParams,
        cropX: Int,
        cropY: Int,
        cropScale: Double,
    ): Path {
        val path = Path()
        val angle = Math.toRadians(ellipse.angle)
        val angleCos = cos(angle)
        val angleSin = sin(angle)
        val radiusX = ellipse.width / 2.0
        val radiusY = ellipse.height / 2.0
        val steps = 72
        for (step in 0..steps) {
            val theta = 2.0 * PI * step / steps
            val x = radiusX * cos(theta)
            val y = radiusY * sin(theta)
            val nativeX = ellipse.centerX + x * angleCos - y * angleSin
            val nativeY = ellipse.centerY + x * angleSin + y * angleCos
            val outputX = ((nativeX - cropX) * cropScale).toFloat()
            val outputY = ((nativeY - cropY) * cropScale).toFloat()
            if (step == 0) path.moveTo(outputX, outputY) else path.lineTo(outputX, outputY)
        }
        path.close()
        return path
    }

    private fun blackBitmap(): Bitmap =
        Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.BLACK)
        }

    fun release() {
        originalCanvas.setBitmap(null)
        originalOutput = null
    }
}

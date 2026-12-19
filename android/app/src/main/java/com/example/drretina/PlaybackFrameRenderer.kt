package com.example.drretina

import android.graphics.Bitmap
import android.graphics.Color
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.roundToInt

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
    private val red = ((color shr 16) and 0xFF).toDouble()
    private val green = ((color shr 8) and 0xFF).toDouble()
    private val blue = (color and 0xFF).toDouble()
    private val scale = size.toDouble() / padSide
    private val contentWidth = (frameWidth * scale).roundToInt().coerceAtLeast(1)
    private val contentHeight = (frameHeight * scale).roundToInt().coerceAtLeast(1)
    private val contentX = (xOffset * scale).roundToInt()
    private val contentY = (yOffset * scale).roundToInt()

    private var source: Bitmap? = null
    private var originalOutput: Bitmap? = null

    private val native = Mat()
    private val scaled = Mat()
    private val clean = Mat()
    private val work = Mat()
    private val blended = Mat()
    private val greenMat = Mat()
    private val overlayMask = Mat()
    private val cropMask = Mat()
    private val masked = Mat()

    init {
        require(frameWidth > 0 && frameHeight > 0 && padSide > 0 && size > 0)
        require(contentX >= 0 && contentY >= 0)
        require(contentX + contentWidth <= size && contentY + contentHeight <= size)
        originalOutput = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        clean.create(size, size, CvType.CV_8UC4)
        clean.setTo(Scalar(0.0, 0.0, 0.0, 255.0))
        greenMat.create(size, size, CvType.CV_8UC4)
        greenMat.setTo(Scalar(red, green, blue, 255.0))
        overlayMask.create(size, size, CvType.CV_8UC1)
        cropMask.create(frameHeight, frameWidth, CvType.CV_8UC1)
    }

    fun render(
        original: Bitmap,
        first: EllipseParams?,
        second: EllipseParams?,
        fraction: Float,
        cls: ClsPrediction?,
    ): PlaybackFrame {
        require(original.width == frameWidth && original.height == frameHeight)
        if (source !== original) {
            Utils.bitmapToMat(original, native)
            clean.setTo(Scalar(0.0, 0.0, 0.0, 255.0))
            Imgproc.resize(
                native,
                scaled,
                Size(contentWidth.toDouble(), contentHeight.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_AREA,
            )
            val roi = clean.submat(Rect(contentX, contentY, contentWidth, contentHeight))
            try {
                scaled.copyTo(roi)
            } finally {
                roi.release()
            }
            source = original
        }

        clean.copyTo(work)
        val interpolated = PlaybackPolicy.interpolateEllipse(first, second, fraction)
        if (interpolated != null) {
            val axisWidth = (interpolated.width * size / 2.0).roundToInt()
            val axisHeight = (interpolated.height * size / 2.0).roundToInt()
            if (axisWidth > 0 && axisHeight > 0) {
                overlayMask.setTo(Scalar(0.0))
                Imgproc.ellipse(
                    overlayMask,
                    Point(interpolated.centerX * size, interpolated.centerY * size),
                    Size(axisWidth.toDouble(), axisHeight.toDouble()),
                    interpolated.angle,
                    0.0,
                    360.0,
                    Scalar(255.0),
                    -1,
                )
                Core.addWeighted(clean, 0.45, greenMat, 0.55, 0.0, blended)
                blended.copyTo(work, overlayMask)
            }
        }
        val output = originalOutput!!
        Utils.matToBitmap(work, output)
        return PlaybackFrame(output, if (cls == null) null else renderCrop(cls))
    }

    private fun renderCrop(prediction: ClsPrediction): Bitmap {
        val ellipse = prediction.ellipse
        val crop = prediction.crop
        if (ellipse == null || crop == null) return blackBitmap()
        val nativeEllipse = ellipse.toNative(padSide, xOffset, yOffset)
        val axisWidth = (nativeEllipse.width / 2.0).roundToInt()
        val axisHeight = (nativeEllipse.height / 2.0).roundToInt()
        if (axisWidth <= 0 || axisHeight <= 0) return blackBitmap()

        cropMask.setTo(Scalar(0.0))
        Imgproc.ellipse(
            cropMask,
            Point(nativeEllipse.centerX, nativeEllipse.centerY),
            Size(axisWidth.toDouble(), axisHeight.toDouble()),
            nativeEllipse.angle,
            0.0,
            360.0,
            Scalar(255.0),
            -1,
        )
        Core.bitwise_and(native, native, masked, cropMask)
        val pixelCrop = crop.toNative(padSide, xOffset, yOffset)
        val cropped = cropAndPadRgba(masked, pixelCrop)
        val scaledCrop = Mat()
        try {
            Imgproc.resize(
                cropped,
                scaledCrop,
                Size(size.toDouble(), size.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_LINEAR,
            )
            val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(scaledCrop, bitmap)
            return bitmap
        } finally {
            cropped.release()
            scaledCrop.release()
        }
    }

    private fun cropAndPadRgba(source: Mat, crop: PixelCrop): Mat {
        val half = crop.size / 2
        val x1 = (crop.centerX - half).toInt()
        val y1 = (crop.centerY - half).toInt()
        val x2 = x1 + crop.size
        val y2 = y1 + crop.size
        val canvas = Mat.zeros(crop.size, crop.size, source.type())
        canvas.setTo(Scalar(0.0, 0.0, 0.0, 255.0))
        val sx1 = maxOf(0, x1)
        val sy1 = maxOf(0, y1)
        val sx2 = minOf(source.cols(), x2)
        val sy2 = minOf(source.rows(), y2)
        if (sx2 > sx1 && sy2 > sy1) {
            val srcRoi = source.submat(Rect(sx1, sy1, sx2 - sx1, sy2 - sy1))
            val dstRoi = canvas.submat(
                Rect(sx1 - x1, sy1 - y1, sx2 - sx1, sy2 - sy1)
            )
            try {
                srcRoi.copyTo(dstRoi)
            } finally {
                srcRoi.release()
                dstRoi.release()
            }
        }
        return canvas
    }

    private fun blackBitmap(): Bitmap =
        Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.BLACK)
        }

    fun release() {
        source = null
        native.release()
        scaled.release()
        clean.release()
        work.release()
        blended.release()
        greenMat.release()
        overlayMask.release()
        cropMask.release()
        masked.release()
    }
}

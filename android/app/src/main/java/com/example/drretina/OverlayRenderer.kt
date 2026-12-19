package com.example.drretina

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.roundToInt

internal class OverlayRenderer(color: Int) {
    private val red = ((color shr 16) and 0xFF).toDouble()
    private val green = ((color shr 8) and 0xFF).toDouble()
    private val blue = (color and 0xFF).toDouble()

    private var source: Bitmap? = null
    private var overlay: Bitmap? = null
    private var width = -1
    private var height = -1

    private val clean = Mat()
    private val work = Mat()
    private val blended = Mat()
    private val greenMat = Mat()
    private val ellipseMask = Mat()

    fun render(
        original: Bitmap,
        first: EllipseParams?,
        second: EllipseParams?,
        fraction: Float,
    ): Bitmap {
        val w = original.width
        val h = original.height
        if (overlay == null) {
            width = w
            height = h
            overlay = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            greenMat.create(h, w, CvType.CV_8UC4)
            greenMat.setTo(Scalar(red, green, blue, 255.0))
            ellipseMask.create(h, w, CvType.CV_8UC1)
        } else if (w != width || h != height) {
            throw IllegalArgumentException("overlay dimensions changed during playback")
        }

        if (source !== original) {
            Utils.bitmapToMat(original, clean)
            source = original
        }
        clean.copyTo(work)
        val interpolated = PlaybackPolicy.interpolateEllipse(first, second, fraction)
        if (interpolated != null) {
            val ellipse = PlaybackPolicy.overlayEllipse(interpolated, w, h)
            val axisWidth = (ellipse.width / 2.0).roundToInt()
            val axisHeight = (ellipse.height / 2.0).roundToInt()
            if (axisWidth > 0 && axisHeight > 0) {
                ellipseMask.setTo(Scalar(0.0))
                Imgproc.ellipse(
                    ellipseMask,
                    Point(ellipse.centerX, ellipse.centerY),
                    Size(axisWidth.toDouble(), axisHeight.toDouble()),
                    ellipse.angle,
                    0.0,
                    360.0,
                    Scalar(255.0),
                    -1,
                )
                Core.addWeighted(clean, 0.45, greenMat, 0.55, 0.0, blended)
                blended.copyTo(work, ellipseMask)
            }
        }
        val output = overlay!!
        Utils.matToBitmap(work, output)
        return output
    }

    fun release() {
        source = null
        clean.release()
        work.release()
        blended.release()
        greenMat.release()
        ellipseMask.release()
    }
}

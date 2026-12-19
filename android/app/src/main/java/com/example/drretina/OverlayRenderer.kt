package com.example.drretina

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

internal class OverlayRenderer(color: Int) {
    private val red = ((color shr 16) and 0xFF).toDouble()
    private val green = ((color shr 8) and 0xFF).toDouble()
    private val blue = (color and 0xFF).toDouble()

    private var source: Bitmap? = null
    private var overlay: Bitmap? = null
    private var width = -1
    private var height = -1
    private var probWidth = -1
    private var probHeight = -1
    private var smallPixels = FloatArray(0)

    private val clean = Mat()
    private val work = Mat()
    private val blended = Mat()
    private val greenMat = Mat()
    private val smallMask = Mat()
    private val largeMask = Mat()
    private val binaryMask = Mat()

    fun render(
        original: Bitmap,
        p0: FloatArray,
        p1: FloatArray,
        probW: Int,
        probH: Int,
        fraction: Float,
    ): Bitmap {
        val w = original.width
        val h = original.height
        if (overlay == null) {
            width = w
            height = h
            probWidth = probW
            probHeight = probH
            smallPixels = FloatArray(probW * probH)
            overlay = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            greenMat.create(h, w, CvType.CV_8UC4)
            greenMat.setTo(Scalar(red, green, blue, 255.0))
            smallMask.create(probH, probW, CvType.CV_32FC1)
        } else if (w != width || h != height || probW != probWidth || probH != probHeight) {
            throw IllegalArgumentException("overlay dimensions changed during playback")
        }
        require(p0.size == smallPixels.size && p1.size == smallPixels.size)

        if (source !== original) {
            Utils.bitmapToMat(original, clean)
            source = original
        }
        for (i in smallPixels.indices) {
            smallPixels[i] = ((1f - fraction) * p0[i] + fraction * p1[i]).coerceIn(0f, 1f)
        }
        smallMask.put(0, 0, smallPixels)
        Imgproc.resize(smallMask, largeMask, Size(width.toDouble(), height.toDouble()))
        Core.compare(largeMask, Scalar(0.5), binaryMask, Core.CMP_GT)
        clean.copyTo(work)
        Core.addWeighted(clean, 0.45, greenMat, 0.55, 0.0, blended)
        blended.copyTo(work, binaryMask)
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
        smallMask.release()
        largeMask.release()
        binaryMask.release()
    }
}

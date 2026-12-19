package com.example.drretina

import java.io.Closeable
import java.io.File
import kotlin.math.roundToInt

data class PixelCrop(
    val centerX: Double,
    val centerY: Double,
    val size: Int,
)

data class NormalizedCrop(
    val centerX: Double,
    val centerY: Double,
    val size: Double,
) {
    fun toNative(padSide: Int, xOffset: Int, yOffset: Int): PixelCrop {
        require(padSide > 0)
        return PixelCrop(
            centerX * padSide - xOffset,
            centerY * padSide - yOffset,
            (size * padSide).roundToInt().coerceAtLeast(1),
        )
    }
}

data class SegPrediction(
    val frameIndex: Long,
    val ptsUs: Long,
    val ellipse: EllipseParams?,
)

data class ClsPrediction(
    val frameIndex: Long,
    val ptsUs: Long,
    val ellipse: EllipseParams?,
    val crop: NormalizedCrop?,
    val probability: Float,
)

data class PredictionSet(
    val seg: List<SegPrediction>,
    val cls: List<ClsPrediction>,
)

internal class PredictionCsvWriter(file: File) : Closeable {
    private val writer = file.bufferedWriter()

    init {
        writer.write(HEADER)
        writer.newLine()
    }

    fun writeSeg(prediction: SegPrediction) {
        writeRow("seg", prediction.frameIndex, prediction.ptsUs, prediction.ellipse, null, null)
    }

    fun writeCls(prediction: ClsPrediction) {
        writeRow(
            "cls",
            prediction.frameIndex,
            prediction.ptsUs,
            prediction.ellipse,
            prediction.crop,
            prediction.probability,
        )
    }

    private fun writeRow(
        type: String,
        frameIndex: Long,
        ptsUs: Long,
        ellipse: EllipseParams?,
        crop: NormalizedCrop?,
        probability: Float?,
    ) {
        val fields = mutableListOf(type, frameIndex.toString(), ptsUs.toString())
        if (ellipse == null) {
            repeat(5) { fields.add("") }
        } else {
            fields.add(ellipse.centerX.toString())
            fields.add(ellipse.centerY.toString())
            fields.add(ellipse.width.toString())
            fields.add(ellipse.height.toString())
            fields.add(ellipse.angle.toString())
        }
        if (crop == null) {
            repeat(3) { fields.add("") }
        } else {
            fields.add(crop.centerX.toString())
            fields.add(crop.centerY.toString())
            fields.add(crop.size.toString())
        }
        fields.add(probability?.toString() ?: "")
        writer.write(fields.joinToString(","))
        writer.newLine()
    }

    override fun close() {
        writer.close()
    }

    internal companion object {
        const val HEADER =
            "type,frame_index,pts_us,cx,cy,width,height,angle,crop_cx,crop_cy,crop_size,probability"
    }
}

internal object PredictionCsvReader {
    fun read(file: File): PredictionSet {
        val seg = mutableListOf<SegPrediction>()
        val cls = mutableListOf<ClsPrediction>()
        file.bufferedReader().use { reader ->
            val header = reader.readLine() ?: throw IllegalStateException("empty predictions file")
            require(header == PredictionCsvWriter.HEADER) { "unexpected predictions header" }
            reader.forEachLine { line ->
                if (line.isNotBlank()) {
                    val columns = line.split(',')
                    require(columns.size == 12) { "invalid predictions row" }
                    val frameIndex = columns[1].toLong()
                    val ptsUs = columns[2].toLong()
                    val ellipse = readEllipse(columns)
                    when (columns[0]) {
                        "seg" -> seg.add(SegPrediction(frameIndex, ptsUs, ellipse))
                        "cls" -> cls.add(
                            ClsPrediction(
                                frameIndex,
                                ptsUs,
                                ellipse,
                                readCrop(columns),
                                columns[11].toFloat(),
                            )
                        )
                        else -> throw IllegalStateException("unknown prediction type ${columns[0]}")
                    }
                }
            }
        }
        return PredictionSet(seg.sortedBy { it.frameIndex }, cls.sortedBy { it.frameIndex })
    }

    private fun readEllipse(columns: List<String>): EllipseParams? {
        if (columns[3].isEmpty()) return null
        require((3..7).all { columns[it].isNotEmpty() }) { "incomplete ellipse" }
        return EllipseParams(
            columns[3].toDouble(),
            columns[4].toDouble(),
            columns[5].toDouble(),
            columns[6].toDouble(),
            columns[7].toDouble(),
        )
    }

    private fun readCrop(columns: List<String>): NormalizedCrop? {
        if (columns[8].isEmpty()) return null
        require((8..10).all { columns[it].isNotEmpty() }) { "incomplete crop" }
        return NormalizedCrop(
            columns[8].toDouble(),
            columns[9].toDouble(),
            columns[10].toDouble(),
        )
    }
}

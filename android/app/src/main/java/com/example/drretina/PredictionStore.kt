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
        if (padSide <= 0) {
            throw VideoError.AnalysisFailed(
                IllegalArgumentException("padSide=$padSide must be > 0")
            )
        }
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
        // Keep exact same format as before — Double.toString() and Float.toString()
        // are locale-independent in Kotlin/JVM (always use '.' as decimal separator).
        // Changing the format would alter CSV bytes even if parsed values are equal.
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
            val header = reader.readLine()
                ?: throw VideoError.InvalidPredictionsFile("empty file")
            if (header != PredictionCsvWriter.HEADER) {
                throw VideoError.InvalidPredictionsFile(
                    "unexpected header: '$header', expected '${PredictionCsvWriter.HEADER}'"
                )
            }
            var lineNum = 1
            reader.forEachLine { line ->
                lineNum++
                if (line.isNotBlank()) {
                    val columns = line.split(',')
                    if (columns.size != 12) {
                        throw VideoError.InvalidPredictionsFile(
                            "line $lineNum: expected 12 columns, got ${columns.size}: '$line'"
                        )
                    }
                    val frameIndex = parseLong(columns[1], lineNum, "frame_index")
                    val ptsUs = parseLong(columns[2], lineNum, "pts_us")
                    val ellipse = readEllipse(columns, lineNum)
                    when (columns[0]) {
                        "seg" -> seg.add(SegPrediction(frameIndex, ptsUs, ellipse))
                        "cls" -> cls.add(
                            ClsPrediction(
                                frameIndex,
                                ptsUs,
                                ellipse,
                                readCrop(columns, lineNum),
                                parseFloat(columns[11], lineNum, "probability"),
                            )
                        )
                        else -> throw VideoError.InvalidPredictionsFile(
                            "line $lineNum: unknown type '${columns[0]}'"
                        )
                    }
                }
            }
        }
        return PredictionSet(seg.sortedBy { it.frameIndex }, cls.sortedBy { it.frameIndex })
    }

    private fun parseLong(value: String, lineNum: Int, field: String): Long {
        return value.toLongOrNull()
            ?: throw VideoError.InvalidPredictionsFile(
                "line $lineNum: invalid $field '$value'"
            )
    }

    private fun parseFloat(value: String, lineNum: Int, field: String): Float {
        return value.toFloatOrNull()
            ?: throw VideoError.InvalidPredictionsFile(
                "line $lineNum: invalid $field '$value'"
            )
    }

    private fun parseDouble(value: String, lineNum: Int, field: String): Double {
        return value.toDoubleOrNull()
            ?: throw VideoError.InvalidPredictionsFile(
                "line $lineNum: invalid $field '$value'"
            )
    }

    private fun readEllipse(columns: List<String>, lineNum: Int): EllipseParams? {
        if (columns[3].isEmpty()) {
            // All 5 ellipse fields must be empty together.
            if ((3..7).any { columns[it].isNotEmpty() }) {
                throw VideoError.InvalidPredictionsFile(
                    "line $lineNum: partial ellipse data (some fields empty, others not)"
                )
            }
            return null
        }
        if ((3..7).any { columns[it].isEmpty() }) {
            throw VideoError.InvalidPredictionsFile(
                "line $lineNum: incomplete ellipse (some fields empty, others not)"
            )
        }
        return EllipseParams(
            parseDouble(columns[3], lineNum, "cx"),
            parseDouble(columns[4], lineNum, "cy"),
            parseDouble(columns[5], lineNum, "width"),
            parseDouble(columns[6], lineNum, "height"),
            parseDouble(columns[7], lineNum, "angle"),
        )
    }

    private fun readCrop(columns: List<String>, lineNum: Int): NormalizedCrop? {
        if (columns[8].isEmpty()) {
            if ((8..10).any { columns[it].isNotEmpty() }) {
                throw VideoError.InvalidPredictionsFile(
                    "line $lineNum: partial crop data (some fields empty, others not)"
                )
            }
            return null
        }
        if ((8..10).any { columns[it].isEmpty() }) {
            throw VideoError.InvalidPredictionsFile(
                "line $lineNum: incomplete crop (some fields empty, others not)"
            )
        }
        return NormalizedCrop(
            parseDouble(columns[8], lineNum, "crop_cx"),
            parseDouble(columns[9], lineNum, "crop_cy"),
            parseDouble(columns[10], lineNum, "crop_size"),
        )
    }
}

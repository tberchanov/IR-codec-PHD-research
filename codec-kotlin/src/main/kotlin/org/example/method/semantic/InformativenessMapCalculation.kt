package org.example.method.semantic

import org.example.Configs
import org.example.experiment.fill
import org.example.method.MiniSegmentCodingResult
import org.example.method.SegmentCodingBits
import org.example.method.quantization.percentile
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.max
import org.jetbrains.kotlinx.multik.ndarray.operations.min
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.mapIndexed
import org.jetbrains.kotlinx.multik.ndarray.operations.mapMultiIndexed
import java.io.File
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

fun calculateInformativenessMap(
    segmentsFB: Array<Array<SegmentCodingBits>>, thresholdPercentileFB: Double,
    segmentsSB: Array<Array<SegmentCodingBits>>, thresholdPercentileSB: Double
): D2Array<Double> {
    val informativenessMapFB = calculateInformativenessMap(segmentsFB, thresholdPercentileFB)
    val informativenessMapSB = calculateInformativenessMap(segmentsSB, thresholdPercentileSB)

    return informativenessMapFB.mapMultiIndexed { index, value ->
        val valueSB = informativenessMapSB[index[0], index[1]]
        if (value > 0.0 || valueSB > 0.0) 1.0 else 0.0
    }
}

fun calculateInformativenessMap(segments: Array<Array<SegmentCodingBits>>, thresholdPercentile: Double): D2Array<Double> {
    val informativenessMetricsMap = calculateInformativenessMetricsMap(segments)

    val thresholdValue = informativenessMetricsMap.percentile(thresholdPercentile)

    return informativenessMetricsMap.map { value ->
        if (value > thresholdValue) 1.0 else 0.0
    }
}

private fun calculateInformativenessMetricsMap(segments: Array<Array<SegmentCodingBits>>): D2Array<Double> {
    val highFrequenciesSumSegmentMatrix = calculateOriginalHighFrequenciesSumSegmentMatrix(segments)

    val min = highFrequenciesSumSegmentMatrix.min() ?: 0.0
    val max = highFrequenciesSumSegmentMatrix.max() ?: 0.0

    return if (max == min) {
        // If all values are the same, return a matrix of zeros
        highFrequenciesSumSegmentMatrix.map { 0.0 }
    } else {
        highFrequenciesSumSegmentMatrix.map { value ->
            normalizeMaxMin(min, max, value)
        }
    }
}

private fun calculateOriginalHighFrequenciesSumSegmentMatrix(segments: Array<Array<SegmentCodingBits>>): D2Array<Double> {
    val informativenessMap = Array(
        segments.size * Configs.SEGMENT_WIDTH,
        init = { DoubleArray(segments[0].size * Configs.SEGMENT_HEIGHT) },
    )

    for (k: Int in 0..<informativenessMap.size step Configs.SEGMENT_WIDTH) {
        for (l: Int in 0..<informativenessMap[0].size step Configs.SEGMENT_HEIGHT) {
            val segmentK = k / 8
            val segmentL = l / 8
            val segment = segments[segmentK][segmentL]

            val segmentData = segment.segmentCodingResult

            val highFrequenciesSum11 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A11coding)
            val highFrequenciesSum12 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A12coding)
            val highFrequenciesSum21 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A21coding)
            val highFrequenciesSum22 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A22coding)

            informativenessMap.fill(highFrequenciesSum11, k, l, k + 3, l + 3)
            informativenessMap.fill(highFrequenciesSum12, k + 4, l, k + 7, l + 4)
            informativenessMap.fill(highFrequenciesSum21, k, l + 4, k + 4, l + 7)
            informativenessMap.fill(highFrequenciesSum22, k + 4, l + 4, k + 7, l + 7)

        }
    }

    return mk.ndarray(informativenessMap)
}

private fun calculateOriginalHighFrequenciesSum(segment: SegmentCodingBits): Double {
    val segmentData = segment.segmentCodingResult
    val highFrequenciesSum11 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A11coding)
    val highFrequenciesSum12 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A12coding)
    val highFrequenciesSum21 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A21coding)
    val highFrequenciesSum22 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A22coding)

    return highFrequenciesSum11 + highFrequenciesSum12 + highFrequenciesSum21 + highFrequenciesSum22
}

fun calculateOriginalHighFrequenciesSum(miniSegmentCodingResult: MiniSegmentCodingResult): Double {
    return miniSegmentCodingResult.encodingResult.originalHaarResult.H.sumOf { abs(it) }
}

fun normalizeMaxMin(min: Double, max: Double, value: Double): Double {
    return (value - min) / (max - min)
}

data class Detection(
    val cx: Double,
    val cy: Double,
    val w: Double,
    val h: Double,
)

fun parseDetections(labelsPath: String): List<Detection> {
    if (labelsPath.isBlank()) {
        return emptyList()
    }

    val file = File(labelsPath)
    if (!file.exists()) {
        return emptyList()
    }

    return file.readLines()
        .mapNotNull { line ->
            val trimmed = line.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                return@mapNotNull null
            }

            val parts = trimmed.split(Regex("\\s+"))
            if (parts.size < 5) {
                return@mapNotNull null
            }

            val cx = parts[1].toDoubleOrNull()
            val cy = parts[2].toDoubleOrNull()
            val w = parts[3].toDoubleOrNull()
            val h = parts[4].toDoubleOrNull()

            if (cx == null || cy == null || w == null || h == null) {
                return@mapNotNull null
            }

            Detection(cx, cy, w, h)
        }
}

fun buildObjectInformativenessMap(
    generalInformativenessMap: D2Array<Double>,
    detections: List<Detection>,
): D2Array<Double> {
    if (detections.isEmpty()) {
        return generalInformativenessMap.map { it }
    }

    val height = generalInformativenessMap.shape[0]
    val width = generalInformativenessMap.shape[1]

    val objectMapArray = Array(height) { row ->
        DoubleArray(width) { col ->
            generalInformativenessMap[row, col]
        }
    }

    for (detection in detections) {
        val xMinNorm = max(0.0, detection.cx - detection.w / 2.0)
        val xMaxNorm = min(1.0, detection.cx + detection.w / 2.0)
        val yMinNorm = max(0.0, detection.cy - detection.h / 2.0)
        val yMaxNorm = min(1.0, detection.cy + detection.h / 2.0)

        if (xMinNorm >= xMaxNorm || yMinNorm >= yMaxNorm) {
            continue
        }

        val colMin = floor(xMinNorm * width).toInt().coerceIn(0, width - 1)
        val colMax = (ceil(xMaxNorm * width).toInt() - 1).coerceIn(0, width - 1)
        val rowMin = floor(yMinNorm * height).toInt().coerceIn(0, height - 1)
        val rowMax = (ceil(yMaxNorm * height).toInt() - 1).coerceIn(0, height - 1)

        for (row in rowMin..rowMax) {
            for (col in colMin..colMax) {
                if (generalInformativenessMap[row, col] == 1.0) {
                    objectMapArray[row][col] = 2.0
                }
            }
        }
    }

    return mk.ndarray(objectMapArray)
}

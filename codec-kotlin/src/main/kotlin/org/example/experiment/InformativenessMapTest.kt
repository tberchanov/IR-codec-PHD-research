package org.example.experiment

import org.example.utils.Paths
import org.example.Configs
import org.example.method.calculateImageCodingResult
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.semantic.calculateExclusionMap
import org.example.method.semantic.calculateInformativenessMap
import org.example.method.semantic.buildObjectInformativenessMap
import org.example.method.semantic.parseDetections
import org.example.method.quantization.InformativenessMapQuantizerProvider
import org.example.method.quantization.NoQuantizerMiniSegmentProvider
import org.example.utils.Util
import org.example.utils.Util.combineBytes
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.writeMatrixAsPng16b
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.io.File

fun main() {
    Configs.PRINT_LOGS_CODING = false
    Configs.DROP_HAAR_DIGITS = true
    Configs.NON_INF_MINISEGMENT_EXCLUSION = false

    val imagePngPath = Paths.python("16bit_converted/obj_thermal_088.png")
    val labelsPath = Paths.python("codec/obj_thermal_088/obj_thermal_088.txt")

    val fileName = File(imagePngPath).nameWithoutExtension

    val imageMatrix16bit = readGrayscaleImageAs2DMatrix(imagePngPath)
    val firstByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).first
    }
    val secondByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).second
    }

    val firstByteInformThreshold = 80.0
    val secondByteInformThreshold = 99.0

    val firstByteCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        NoQuantizerMiniSegmentProvider,
        firstByteMatrix,
    )
    val informativenessMapFB = calculateInformativenessMap(firstByteCodingResult.codingData.segments, firstByteInformThreshold)
    mk.writeNPY(
        File(Paths.data("informativenessMap/${fileName}_fb.npy")),
        informativenessMapFB,
    )

    val secondByteCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        NoQuantizerMiniSegmentProvider,
        secondByteMatrix,
    )
    val informativenessMapSB = calculateInformativenessMap(secondByteCodingResult.codingData.segments, secondByteInformThreshold)
    mk.writeNPY(
        File(Paths.data("informativenessMap/${fileName}_sb.npy")),
        informativenessMapSB,
    )

    val generalInformativenessMap = calculateInformativenessMap(
        segmentsFB = firstByteCodingResult.codingData.segments,
        thresholdPercentileFB = firstByteInformThreshold,
        segmentsSB = secondByteCodingResult.codingData.segments,
        thresholdPercentileSB = secondByteInformThreshold,
    )
    mk.writeNPY(
        File(Paths.data("informativenessMap/${fileName}_gen.npy")),
        generalInformativenessMap,
    )

    val detections = parseDetections(labelsPath)
    val objectInformativenessMap = buildObjectInformativenessMap(
        generalInformativenessMap = generalInformativenessMap,
        detections = detections,
    )

    val exclusionMap = calculateExclusionMap(generalInformativenessMap)
    mk.writeNPY(
        File(Paths.data("informativenessMap/${fileName}_ex.npy")),
        exclusionMap,
    )

    Configs.NON_INF_MINISEGMENT_EXCLUSION = true
    val informativenessMapQuantizerProvider = InformativenessMapQuantizerProvider(
        informativenessMap = objectInformativenessMap,
        significantInfoQuantizationCoefficient = 1.0,
        notSignificantInfoQuantizationCoefficient = 10000.0,
        objectInfoQuantizationCoefficient = 1.0,
    )
    val firstByteQuantCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        informativenessMapQuantizerProvider,
        firstByteMatrix,
        exclusionMap = exclusionMap,
    )
    val secondByteQuantCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        informativenessMapQuantizerProvider,
        secondByteMatrix,
        exclusionMap = exclusionMap,
    )
    val decoded16bMatrix = combineBytes(
        high = firstByteQuantCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
        low = secondByteQuantCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
    )
    writeMatrixAsPng16b(decoded16bMatrix, Paths.data("informativenessMap/${fileName}_adaptive_quant.png"))

    val totalCodingBits = firstByteQuantCodingResult.codingData.codesBits + secondByteQuantCodingResult.codingData.codesBits
    val compressionRatio = calculateCompressionRateForImageMatrix(imageMatrix16bit.shape, 16, totalCodingBits)
    println("Adaptive 16b CR: $compressionRatio")
}

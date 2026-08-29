package org.example.experiment

import org.example.utils.Paths
import org.example.Configs
import org.example.method.*
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculateMSE
import org.example.method.metrics.calculatePSNR
import org.example.method.quantization.MiniSegmentQuantizers
import org.example.method.quantization.NoMiniSegmentQuantization
import org.example.utils.Util
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.sumMatrices
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.io.File
import kotlin.math.abs
import org.example.method.quantization.*
import org.example.method.semantic.calculateOriginalHighFrequenciesSum
import org.example.utils.*
import org.example.utils.Util.combineBytes
import org.jetbrains.kotlinx.multik.ndarray.operations.toList

fun main() {
    Configs.PRINT_LOGS_CODING = false
    Configs.DROP_HAAR_DIGITS = true
    Configs.NON_INF_MINISEGMENT_EXCLUSION = false

    val imagePngPath = Paths.python("16bit_converted/thermal_085.png")
    val fileName = File(imagePngPath).nameWithoutExtension

    val imageMatrix16bit = readGrayscaleImageAs2DMatrix(imagePngPath)
    val firstByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).first
    }
    val secondByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).second
    }

//        highFrequenciesMatrix16b,

    val highFrequenciesMatrixFB = calculateOriginalHighFrequenciesSumMiniSegmentMatrix(firstByteMatrix)
    mk.writeNPY(
        File(Paths.data("highFrequenciesMatrix/${fileName}_fb.npy")),
        highFrequenciesMatrixFB,
    )

    val highFrequenciesMatrixSB = calculateOriginalHighFrequenciesSumMiniSegmentMatrix(secondByteMatrix)
    mk.writeNPY(
        File(Paths.data("highFrequenciesMatrix/${fileName}_sb.npy")),
        highFrequenciesMatrixSB,
    )

    val combinedMatrices = sumMatrices(highFrequenciesMatrixFB, highFrequenciesMatrixSB)
    mk.writeNPY(
        File(Paths.data("highFrequenciesMatrix/${fileName}_combined.npy")),
        combinedMatrices,
    )

    val quantization = 10000.0
    val thresholdPercent = 80.0
    val firstByteQuentizerProvider = HighFrequenciesQuantizerProvider(
        highFrequenciesMatrixFB,
        thresholdPercent = thresholdPercent,
        significantInfoQuantizationCoefficient = 1.0,
        notSignificantInfoQuantizationCoefficient = quantization,
    )
    val secondByteQuentizerProvider = HighFrequenciesQuantizerProvider(
        highFrequenciesMatrixSB,
        thresholdPercent = thresholdPercent,
        significantInfoQuantizationCoefficient = 1.0,
        notSignificantInfoQuantizationCoefficient = quantization,
    )

    val firstByteCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        firstByteQuentizerProvider,
        firstByteMatrix,
    )
    val highFrequenciesMatrixEncodedFB = calculateEncodedHighFrequenciesSumMiniSegmentMatrix(firstByteCodingResult.codingData.segments)
    mk.writeNPY(
        File(Paths.data("highFrequenciesMatrix/${fileName}_fb_enc.npy")),
        highFrequenciesMatrixEncodedFB,
    )

    val secondByteCodingResult = calculateImageCodingResult(
        Configs.MAX_8_BIT_VALUE,
        secondByteQuentizerProvider,
        secondByteMatrix,
    )
    val highFrequenciesMatrixEncodedSB = calculateEncodedHighFrequenciesSumMiniSegmentMatrix(secondByteCodingResult.codingData.segments)
    mk.writeNPY(
        File(Paths.data("highFrequenciesMatrix/${fileName}_sb_enc.npy")),
        highFrequenciesMatrixEncodedSB,
    )

//        Configs.MAX_16_BIT_VALUE,
//        noQuantizer,
//        imageMatrix16bit,
//    ).compressionMetrics.resultMatrixAfterHaarAndDiff
    val decoded16bMatrix = combineBytes(
        high = firstByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
        low = secondByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
    )
    writeMatrixAsPng16b(decoded16bMatrix, Paths.data("highFrequenciesMatrix/${fileName}_adaptive_q.png"))

    val psnr = calculatePSNR(Configs.MAX_16_BIT_VALUE, imageMatrix16bit.toList().toLongArray(), decoded16bMatrix.toList().toLongArray())
    println("Adaptive 16b PSNR: $psnr")
    val mse = calculateMSE(imageMatrix16bit.toList().toLongArray(), decoded16bMatrix.toList().toLongArray())
    println("Adaptive 16b MSE: $mse")
    val totalCodingBits = firstByteCodingResult.codingData.codesBits + secondByteCodingResult.codingData.codesBits
    val compressionRatio = calculateCompressionRateForImageMatrix(imageMatrix16bit.shape, 16, totalCodingBits)
    println("Adaptive 16b CR: $compressionRatio")

//        Configs.MAX_16_BIT_VALUE,
//        ),
//        imageMatrix16bit,
//        codingResult16b.compressionMetrics.resultMatrixAfterHaarAndDiff,
}

fun calculateOriginalHighFrequenciesSumMiniSegmentMatrix(matrix: MultiArray<Int, D2>): D2Array<Double> {
    val highFrequenciesSumMatrix = Array(matrix.shape[0], init = { DoubleArray(matrix.shape[1]) })

    for (k: Int in 0..<matrix.shape[0] step Configs.SEGMENT_WIDTH) {
        for (l: Int in 0..<matrix.shape[1] step Configs.SEGMENT_HEIGHT) {
            val segment = matrix[k..(k + 7), l..(l + 7)]

            val segmentK = k / 8
            val segmentL = l / 8

            val segmentData = calculateSegmentCodingResult(
                MiniSegmentQuantizers.singleQuantizer(NoMiniSegmentQuantization),
                segment,
            )

            val highFrequenciesSum11 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A11coding)
            val highFrequenciesSum12 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A12coding)
            val highFrequenciesSum21 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A21coding)
            val highFrequenciesSum22 = calculateOriginalHighFrequenciesSum(segmentData.segmentEncodingResult.A22coding)

            highFrequenciesSumMatrix.fill(highFrequenciesSum11, k, l, k + 3, l + 3)
            highFrequenciesSumMatrix.fill(highFrequenciesSum12, k + 4, l, k + 7, l + 4)
            highFrequenciesSumMatrix.fill(highFrequenciesSum21, k, l + 4, k + 4, l + 7)
            highFrequenciesSumMatrix.fill(highFrequenciesSum22, k + 4, l + 4, k + 7, l + 7)
        }
    }

    return mk.ndarray(highFrequenciesSumMatrix)
}

fun calculateEncodedHighFrequenciesSumMiniSegmentMatrix(segments: Array<Array<SegmentCodingBits>>,): D2Array<Double> {
    val highFrequenciesSumMatrix = Array(
        segments.size * Configs.SEGMENT_WIDTH,
        init = { DoubleArray(segments[0].size * Configs.SEGMENT_HEIGHT) },
    )

    for (k: Int in 0..<highFrequenciesSumMatrix.size step Configs.SEGMENT_WIDTH) {
        for (l: Int in 0..<highFrequenciesSumMatrix[0].size step Configs.SEGMENT_HEIGHT) {
            val segmentK = k / 8
            val segmentL = l / 8
            val segment = segments[segmentK][segmentL]

            val segmentData = segment.segmentCodingResult

            val highFrequenciesSum11 = calculateEncodedHighFrequenciesSum(segmentData.segmentEncodingResult.A11coding)
            val highFrequenciesSum12 = calculateEncodedHighFrequenciesSum(segmentData.segmentEncodingResult.A12coding)
            val highFrequenciesSum21 = calculateEncodedHighFrequenciesSum(segmentData.segmentEncodingResult.A21coding)
            val highFrequenciesSum22 = calculateEncodedHighFrequenciesSum(segmentData.segmentEncodingResult.A22coding)

            highFrequenciesSumMatrix.fill(highFrequenciesSum11, k, l, k + 3, l + 3)
            highFrequenciesSumMatrix.fill(highFrequenciesSum12, k + 4, l, k + 7, l + 4)
            highFrequenciesSumMatrix.fill(highFrequenciesSum21, k, l + 4, k + 4, l + 7)
            highFrequenciesSumMatrix.fill(highFrequenciesSum22, k + 4, l + 4, k + 7, l + 7)
        }
    }

    return mk.ndarray(highFrequenciesSumMatrix)
}

private fun calculateEncodedHighFrequenciesSum(miniSegmentCodingResult: MiniSegmentCodingResult): Double {
    return miniSegmentCodingResult.encodingResult.encodedHaarResult.H.sumOf { abs(it) }
}
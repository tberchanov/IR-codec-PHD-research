package org.example.method

import org.example.*
import org.example.Configs.MAX_16_BIT_VALUE
import org.example.Configs.MAX_8_BIT_VALUE
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import org.example.method.metrics.*
import org.example.method.additionalInfo.*
import org.example.utils.toLongArray
import org.jetbrains.kotlinx.multik.ndarray.data.*
import org.example.Configs.SEGMENT_WIDTH
import org.example.Configs.SEGMENT_HEIGHT
import org.example.experiment.CodesMaskCalculator
import org.example.method.quantization.MiniSegmentQuantizer
import org.example.method.quantization.QuantizerProvider
import org.example.method.quantization.SingleQuantizerProvider
import org.example.utils.Util
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.max
import org.jetbrains.kotlinx.multik.ndarray.operations.min

data class ImageCodingResult(
    val codingData: CodingData,
    val compressionMetrics: CompressionMetrics,
)

data class CompressionMetrics(
    val stdDevSegments: D2Array<Double>,
    val psnrSegments: D2Array<Double>,
    val totalPsnr: Double,
    val totalStdDev: Double,
    val resultMatrixAfterHaarAndDiff: D2Array<Int>,
)

/*fun calculateCompMetricsForImageMatrix(max: Long, matrix: MultiArray<Int, D2>): CompressionMetrics {
    val segmentsMatrixStdDev = mk.zeros<Double>(
        matrix.shape[0] / SEGMENT_WIDTH,
        matrix.shape[1] / SEGMENT_HEIGHT,
    )
    val segmentsMatrixPsnr = mk.zeros<Double>(
        matrix.shape[0] / SEGMENT_WIDTH,
        matrix.shape[1] / SEGMENT_HEIGHT,
    )

    val resultMatrixAfterHaarAndDiff = mk.zeros<Int>(matrix.shape[0], matrix.shape[1])

    for (k: Int in 0..<matrix.shape[0] step SEGMENT_WIDTH) {
        for (l: Int in 0..<matrix.shape[1] step SEGMENT_HEIGHT) {

            val segmentAfterHaarAndDiff = calculateSegmentCodingResult(matrix[k..(k + 7), l..(l + 7)]).decodedSegment

//            segmentsMatrixStdDev[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] =
//                calculateSegmentStdDev(matrix[k..(k + 7), l..(l + 7)]).average()
            segmentsMatrixStdDev[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] = calculateStdDev(
                segmentAfterHaarAndDiff.toList().toLongArray(),
                matrix[k..(k + 7), l..(l + 7)].toList().toLongArray(),
            )

//            segmentsMatrixPsnr[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] =
//                calculateSegmentPsnr(max, matrix[k..(k + 7), l..(l + 7)]).average()
            segmentsMatrixPsnr[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] = calculatePSNR(
                max,
                segmentAfterHaarAndDiff.toList().toLongArray(),
                matrix[k..(k + 7), l..(l + 7)].toList().toLongArray(),
            )

            for (i in k..(k + 7)) {
                for (j in l..(l + 7)) {
                    resultMatrixAfterHaarAndDiff[i, j] = segmentAfterHaarAndDiff[i % 8, j % 8]
                }
            }
        }
    }

    return CompressionMetrics(
        stdDevSegments = segmentsMatrixStdDev,
        psnrSegments = segmentsMatrixPsnr,
        totalPsnr = calculatePSNR(
            max,
            matrix.toList().toLongArray(),
            resultMatrixAfterHaarAndDiff.toList().toLongArray()
        ),
        totalStdDev = calculateStdDev(
            matrix.toList().toLongArray(),
            resultMatrixAfterHaarAndDiff.toList().toLongArray()
        ),
        resultMatrixAfterHaarAndDiff = resultMatrixAfterHaarAndDiff,
    )
}*/

fun calculateImageCodingResult(
    maxPossibleValue: Long,
    quantizerProvider: QuantizerProvider,
    matrix: MultiArray<Int, D2>,
    exclusionMap: D2Array<Int>? = null,
): ImageCodingResult {
    var totalCodingBits = 0L
    val additionalInfoList = mutableListOf<AdditionalInfo>()

    val segments = Array<Array<SegmentCodingBits?>>(matrix.shape[0] / 8) { k ->
        Array<SegmentCodingBits?>(matrix.shape[1] / 8) { null }
    }

    val segmentsMatrixStdDev = mk.zeros<Double>(
        matrix.shape[0] / SEGMENT_WIDTH,
        matrix.shape[1] / SEGMENT_HEIGHT,
    )
    val segmentsMatrixPsnr = mk.zeros<Double>(
        matrix.shape[0] / SEGMENT_WIDTH,
        matrix.shape[1] / SEGMENT_HEIGHT,
    )

    val resultMatrixAfterHaarAndDiff = mk.zeros<Int>(matrix.shape[0], matrix.shape[1])

    for (k: Int in 0..<matrix.shape[0] step SEGMENT_WIDTH) {
        for (l: Int in 0..<matrix.shape[1] step SEGMENT_HEIGHT) {
            val segment = matrix[k..(k + 7), l..(l + 7)]
            if (Configs.PRINT_LOGS_CODING) {
                println()
            }
            val segmentK = k / 8
            val segmentL = l / 8
            if (Configs.PRINT_LOGS_CODING) {
                println("calculateSegment[$segmentK][$segmentL]: \n$segment\n")
            }

            val exclusionSegment = exclusionMap?.let { exclusionMap ->
                exclusionMap[k..(k + 7), l..(l + 7)]
            }

            val segmentCodingResult = calculateSegmentCodingResult(
                quantizerProvider.getQuantizersBySegmentKL(segmentK, segmentL),
                segment,
                segmentExclusionMap = exclusionSegment,
            )
            val segmentCodesBits = segmentCodingResult.segmentEncodingResult.codesBits
            val segmentAdditionalInfo = segmentCodingResult.segmentEncodingResult.additionalInfo

            totalCodingBits += segmentCodesBits
            additionalInfoList.add(segmentAdditionalInfo)

            segments[segmentK][segmentL] = SegmentCodingBits(
                k = segmentK,
                l = segmentL,
                segmentCodingResult = segmentCodingResult,
                encodedAdditionalInfo = EncodedAdditionalInfo(
                    minArr = HuffmanNode.encode(segmentAdditionalInfo.minArr.toLongArray())!!,
                    maxAbsH = HuffmanNode.encode(segmentAdditionalInfo.maxAbsH.toLongArray())!!,
                    signComponents = HuffmanNode.encode(segmentAdditionalInfo.signComponents.toLongArray())!!,
                ),
                segmentValues = segment,
            )

            val segmentAfterHaarAndDiff = segmentCodingResult.decodedSegment

            segmentsMatrixStdDev[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] = calculateStdDev(
                segmentAfterHaarAndDiff.toList().toLongArray(),
                matrix[k..(k + 7), l..(l + 7)].toList().toLongArray(),
            )

            segmentsMatrixPsnr[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] = calculatePSNR(
                maxPossibleValue,
                segmentAfterHaarAndDiff.toList().toLongArray(),
                matrix[k..(k + 7), l..(l + 7)].toList().toLongArray(),
            )

            for (i in k..(k + 7)) {
                for (j in l..(l + 7)) {
                    resultMatrixAfterHaarAndDiff[i, j] = segmentAfterHaarAndDiff[i % 8, j % 8]
                }
            }
        }
    }

    val sanitizedSegments = segments.map { it.requireNoNulls() }.toTypedArray()

    val codingData = CodingData(
        codesBits = totalCodingBits,
        additionalInfoGroupsBits = encodeHuffmanAdditionalInfoGroupsBits(additionalInfoList),
        additionalInfoGroupsBitsBySegments = encodeHuffmanAdditionalInfoGroupsBitsBySegments(additionalInfoList),
        segments = sanitizedSegments,
        encodedMaxL = HuffmanNode.encode(additionalInfoList.map { it.maxL.toLong() }.toLongArray())!!,
        totalEncodedAdditionalInfo = createEncodedAdditionalInfo(additionalInfoList),
        maskCode = CodesMaskCalculator(matrix),
    )

    if (Configs.PRINT_LOGS_CODING) {
        println("Encoded groupped additional info bits: ${codingData.additionalInfoGroupsBits}")
        println("Encoded additionalInfoGroupsBitsBySegments: ${codingData.additionalInfoGroupsBitsBySegments}")
    }

    return ImageCodingResult(
        codingData = codingData,
        compressionMetrics = CompressionMetrics(
            stdDevSegments = segmentsMatrixStdDev,
            psnrSegments = segmentsMatrixPsnr,
            totalPsnr = calculatePSNR(
                maxPossibleValue,
                matrix.toList().toLongArray(),
                resultMatrixAfterHaarAndDiff.toList().toLongArray()
            ),
            totalStdDev = calculateStdDev(
                matrix.toList().toLongArray(),
                resultMatrixAfterHaarAndDiff.toList().toLongArray()
            ),
            resultMatrixAfterHaarAndDiff = resultMatrixAfterHaarAndDiff,
        )
    )
}

fun calculateImageCodingResult(
    maxPossibleValue: Long,
    quantizer: MiniSegmentQuantizer,
    matrix: MultiArray<Int, D2>,
): ImageCodingResult {
    return calculateImageCodingResult(
        maxPossibleValue,
        SingleQuantizerProvider(quantizer),
        matrix,
    )
}

fun calculateImageWithByteSplitting(
    picturePathPng: String,
    firstByteQuantizer: MiniSegmentQuantizer,
    secondByteQuantizer: MiniSegmentQuantizer,
): ImageCodingByteSplittingResult {
    val matrix16bit = readGrayscaleImageAs2DMatrix(picturePathPng)
    return calculateImageWithByteSplitting(
        matrix16bit,
        firstByteQuantizer,
        secondByteQuantizer,
    )
}

fun calculateImageWithByteSplitting(
    matrix16bit: MultiArray<Int, D2>,
    firstByteQuantizer: MiniSegmentQuantizer,
    secondByteQuantizer: MiniSegmentQuantizer,
): ImageCodingByteSplittingResult {

    println("original max: ${matrix16bit.max()}")
    println("original min: ${matrix16bit.min()}")

    val firstByteMatrix = matrix16bit.map {
        Util.extractBytes(it).first
    }

    println("original 1byte max: ${firstByteMatrix.max()}")
    println("original 1byte min: ${firstByteMatrix.min()}")

    val secondByteMatrix = matrix16bit.map {
        Util.extractBytes(it).second
    }

    println("original 2byte max: ${secondByteMatrix.max()}")
    println("original 2byte min: ${secondByteMatrix.min()}")

    val firstByteMatrixCodingResult = calculateImageCodingResult(
        MAX_8_BIT_VALUE,
        firstByteQuantizer,
        firstByteMatrix,
    )

    val secondByteMatrixCodingResult = calculateImageCodingResult(
        MAX_8_BIT_VALUE,
        secondByteQuantizer,
        secondByteMatrix,
    )

    println("decoded 1 byte max: ${firstByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff.max()}")
    println("decoded 1 byte min: ${firstByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff.min()}")

    println("decoded 2 byte max: ${secondByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff.max()}")
    println("decoded 2 byte min: ${secondByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff.min()}")

    val matrix16bitDecoded = Util.combineBytes(
        firstByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
        secondByteMatrixCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
    )

    val fullyDecodedOn2MatricesTotalPSNR = calculatePSNR(
        MAX_16_BIT_VALUE,
        matrix16bit.toList().toLongArray(),
        matrix16bitDecoded.toList().toLongArray(),
    )
    val fullyDecodedOn2MatricesTotalStdDev = calculateStdDev(
        matrix16bit.toList().toLongArray(),
        matrix16bitDecoded.toList().toLongArray(),
    )
    val matrix16bitDecodedCR = calculateCompressionRateForImageMatrix(
        matrix16bit.shape,
        16,
        firstByteMatrixCodingResult.codingData.codesBits + secondByteMatrixCodingResult.codingData.codesBits,
    )

    return ImageCodingByteSplittingResult(
        firstByteMatrixCodingResult = firstByteMatrixCodingResult,
        secondByteMatrixCodingResult = secondByteMatrixCodingResult,
        decodedImage = matrix16bitDecoded,
        fullyDecodedOn2MatricesTotalPSNR = fullyDecodedOn2MatricesTotalPSNR,
        fullyDecodedOn2MatricesTotalStdDev = fullyDecodedOn2MatricesTotalStdDev,
        fullyDecodedOn2MatricesCR = matrix16bitDecodedCR
    )
}

data class ImageCodingByteSplittingResult(
    val firstByteMatrixCodingResult: ImageCodingResult,
    val secondByteMatrixCodingResult: ImageCodingResult,
    val decodedImage: D2Array<Int>,
    val fullyDecodedOn2MatricesTotalPSNR: Double,
    val fullyDecodedOn2MatricesTotalStdDev: Double,
    val fullyDecodedOn2MatricesCR: Double,
)
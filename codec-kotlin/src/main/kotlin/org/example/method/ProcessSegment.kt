package org.example.method

import org.example.method.additionalInfo.AdditionalInfo
import org.example.Configs
import org.example.method.additionalInfo.calculateSignComponents
import org.example.method.additionalInfo.getSignsBits
import org.example.method.metrics.calculateBits
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set
import org.jetbrains.kotlinx.multik.ndarray.operations.min
import kotlin.math.absoluteValue
import kotlin.math.floor
import org.example.method.metrics.*
import org.example.method.quantization.MiniSegmentQuantizers

private fun calculateDecodedSegment(
    A11coding: MiniSegmentCodingResult,
    A12coding: MiniSegmentCodingResult,
    A21coding: MiniSegmentCodingResult,
    A22coding: MiniSegmentCodingResult,
): MultiArray<Int, D2> {
    val result = mk.zeros<Int>(8, 8)

//    val A11 = segment[0..3, 0..3]
//    val A11decoded = calculateMiniSegmentCodingResult(A11)
    for (i in 0..3) {
        for (j in 0..3) {
            result[i, j] = A11coding.decodedMiniSegment[i, j]
        }
    }

//    val A12 = segment[4..7, 0..3]
//    val A12decoded = calculateMiniSegmentCodingResult(A12)
    for (i in 4..7) {
        for (j in 0..3) {
            result[i, j] = A12coding.decodedMiniSegment[i - 4, j]
        }
    }

//    val A21 = segment[0..3, 4..7]
//    val A21decoded = calculateMiniSegmentCodingResult(A21)
    for (i in 0..3) {
        for (j in 4..7) {
            result[i, j] = A21coding.decodedMiniSegment[i, j - 4]
        }
    }

//    val A22 = segment[4..7, 4..7]
//    val A22decoded = calculateMiniSegmentCodingResult(A22)
    for (i in 4..7) {
        for (j in 4..7) {
            result[i, j] = A22coding.decodedMiniSegment[i - 4, j - 4]
        }
    }

    return result
}

fun calculateSegmentCodingResult(
    quantizers: MiniSegmentQuantizers,
    segment: MultiArray<Int, D2>,
    segmentExclusionMap: MultiArray<Int, D2>? = null,
): SegmentCodingResult {
    if (Configs.PRINT_LOGS_CODING) {
        println()
    }
    val A11 = retrieveMiniSegment(segment, MiniSegmentPosition.A11, segmentExclusionMap)
    if (Configs.PRINT_LOGS_CODING) {
        println("A11:\n $A11")
    }
    val A11result = calculateMiniSegmentCodingResult(quantizers.quantizerA11, A11)

    if (Configs.PRINT_LOGS_CODING) {
        println()
        println()
    }

    val A12 = retrieveMiniSegment(segment, MiniSegmentPosition.A12, segmentExclusionMap)
    if (Configs.PRINT_LOGS_CODING) {
        println("A12: \n$A12")
    }
    val A12result = calculateMiniSegmentCodingResult(quantizers.quantizerA12, A12)

    if (Configs.PRINT_LOGS_CODING) {
        println()
        println()
    }

    val A21 = retrieveMiniSegment(segment, MiniSegmentPosition.A21, segmentExclusionMap)
    if (Configs.PRINT_LOGS_CODING) {
        println("A21: \n$A21")
    }
    val A21result = calculateMiniSegmentCodingResult(quantizers.quantizerA21, A21)

    if (Configs.PRINT_LOGS_CODING) {
        println()
        println()
    }

    val A22 = retrieveMiniSegment(segment, MiniSegmentPosition.A22, segmentExclusionMap)
    if (Configs.PRINT_LOGS_CODING) {
        println("A22: \n$A22")
    }
    val A22result = calculateMiniSegmentCodingResult(quantizers.quantizerA22, A22)

    if (Configs.PRINT_LOGS_CODING) {
        println()
    }

    val L = listOf(
        A11result.encodingResult.encodedHaarResult.l,
        A12result.encodingResult.encodedHaarResult.l,
        A21result.encodingResult.encodedHaarResult.l,
        A22result.encodingResult.encodedHaarResult.l,
    )
    if (Configs.PRINT_LOGS_CODING) {
        println("L: $L")
    }
    val codeL = calculateCode(L)

    // FIXME Double -> Long conversion loses the fractional part
    val bits = calculateBits(
        codeL,
        A11result.encodingResult.codeH,
        A12result.encodingResult.codeH,
        A21result.encodingResult.codeH,
        A22result.encodingResult.codeH,
    )

    if (Configs.PRINT_LOGS_CODING) {
        println("Bits for segment: $bits")
        println()
    }

    printSegmentProcessingLogs(
        A11 = A11,
        A12 = A12,
        A21 = A21,
        A22 = A22,
        A11result = A11result.encodingResult,
        A12result = A12result.encodingResult,
        A21result = A21result.encodingResult,
        A22result = A22result.encodingResult,
        L = L,
    )

    val additionalInformation = AdditionalInfo(
        minArr = intArrayOf(A11.min()!!, A12.min()!!, A21.min()!!, A22.min()!!),
        maxAbsH = intArrayOf(
            floor(A11result.encodingResult.encodedHaarResult.H.max()).absoluteValue.toInt(),
            floor(A12result.encodingResult.encodedHaarResult.H.max()).absoluteValue.toInt(),
            floor(A21result.encodingResult.encodedHaarResult.H.max()).absoluteValue.toInt(),
            floor(A22result.encodingResult.encodedHaarResult.H.max()).absoluteValue.toInt(),
        ),
        maxL = floor(L.max()).toInt(),
        signComponents = calculateSignComponents(
            listOf(
                getSignsBits(A11result.encodingResult.encodedHaarResult.H),
                getSignsBits(A12result.encodingResult.encodedHaarResult.H),
                getSignsBits(A21result.encodingResult.encodedHaarResult.H),
                getSignsBits(A22result.encodingResult.encodedHaarResult.H),
            ).flatten(),
        ).toIntArray(),
    )

    printLowHighFrequenciesDynamicDiapason(
        L,
        A11result.encodingResult,
        A12result.encodingResult,
        A21result.encodingResult,
        A22result.encodingResult,
    )

    return SegmentCodingResult(
        segmentEncodingResult = SegmentEncodingResult(
            codesBits = bits,
            additionalInfo = additionalInformation,
            codeL = codeL,
            A11coding = A11result,
            A12coding = A12result,
            A21coding = A21result,
            A22coding = A22result,
        ),
        decodedSegment = calculateDecodedSegment(
            A11coding = A11result,
            A12coding = A12result,
            A21coding = A21result,
            A22coding = A22result,
        ),
    )
}

private fun printSegmentProcessingLogs(
    A11: MultiArray<Int, D2>,
    A12: MultiArray<Int, D2>,
    A21: MultiArray<Int, D2>,
    A22: MultiArray<Int, D2>,
    A11result: MiniSegmentEncodingResult,
    A12result: MiniSegmentEncodingResult,
    A21result: MiniSegmentEncodingResult,
    A22result: MiniSegmentEncodingResult,
    L: List<Double>,
) {
    if (!Configs.PRINT_LOGS_CODING) {
        return
    }

    println("=== Deviation MSD ===")

    val diffA11MSD = calculateMSD(A11result.diffSpace.toDoubleArray())
    val haarA11MSD = calculateMSD(A11result.encodedHaarResult.allValues.map { it.absoluteValue }.toDoubleArray())
    val noLhaarA11MSD = calculateMSD(A11result.encodedHaarResult.H.map { it.absoluteValue }.toDoubleArray())

    val diffA12MSD = calculateMSD(A12result.diffSpace.toDoubleArray())
    val haarA12MSD = calculateMSD(A12result.encodedHaarResult.allValues.map { it.absoluteValue }.toDoubleArray())
    val noLhaarA12MSD = calculateMSD(A12result.encodedHaarResult.H.map { it.absoluteValue }.toDoubleArray())

    val diffA21MSD = calculateMSD(A21result.diffSpace.toDoubleArray())
    val haarA21MSD = calculateMSD(A21result.encodedHaarResult.allValues.map { it.absoluteValue }.toDoubleArray())
    val noLhaarA21MSD = calculateMSD(A21result.encodedHaarResult.H.map { it.absoluteValue }.toDoubleArray())


    val diffA22MSD = calculateMSD(A22result.diffSpace.toDoubleArray())
    val haarA22MSD = calculateMSD(A22result.encodedHaarResult.allValues.map { it.absoluteValue }.toDoubleArray())
    val noLhaarA22MSD = calculateMSD(A22result.encodedHaarResult.H.map { it.absoluteValue }.toDoubleArray())

    val L_MSD = calculateMSD(
        doubleArrayOf(
            A11result.encodedHaarResult.l, A12result.encodedHaarResult.l, A21result.encodedHaarResult.l, A22result.encodedHaarResult.l
        )
    )

    println("A11 -> Diff: $diffA11MSD | Haar abs: $haarA11MSD | NO L Haar abs: $noLhaarA11MSD")
    println("A12 -> Diff: $diffA12MSD | Haar abs: $haarA12MSD | NO L Haar abs: $noLhaarA12MSD")
    println("A21 -> Diff: $diffA21MSD | Haar abs: $haarA21MSD | NO L Haar abs: $noLhaarA21MSD")
    println("A22 -> Diff: $diffA22MSD | Haar abs: $haarA22MSD | NO L Haar abs: $noLhaarA22MSD")
    println("L -> $L_MSD")
    println("Total MSD for Haar abs: ${haarA11MSD + haarA12MSD + haarA21MSD + haarA22MSD}")
    println("Total MSD for NO L Haar abs: ${noLhaarA11MSD + noLhaarA12MSD + noLhaarA21MSD + noLhaarA22MSD + L_MSD}")
    println()

    println("=== Additional info ===")
    println("A11 min: ${A11.min()}")
    println("A12 min: ${A12.min()}")
    println("A21 min: ${A21.min()}")
    println("A22 min: ${A22.min()}")

    println()

    println("A11 H sign component: ${getSignsBits(A11result.encodedHaarResult.H)}")
    println("A12 H sign component: ${getSignsBits(A12result.encodedHaarResult.H)}")
    println("A21 H sign component: ${getSignsBits(A21result.encodedHaarResult.H)}")
    println("A22 H sign component: ${getSignsBits(A22result.encodedHaarResult.H)}")

    println()

    println("A11 H max floor: ${floor(A11result.encodedHaarResult.H.max())}")
    println("A12 H max floor: ${floor(A12result.encodedHaarResult.H.max())}")
    println("A21 H max floor: ${floor(A21result.encodedHaarResult.H.max())}")
    println("A22 H max floor: ${floor(A22result.encodedHaarResult.H.max())}")

    println("L max floor: ${floor(L.max())}")
}

private fun printLowHighFrequenciesDynamicDiapason(
    L: List<Double>,
    A11result: MiniSegmentEncodingResult,
    A12result: MiniSegmentEncodingResult,
    A21result: MiniSegmentEncodingResult,
    A22result: MiniSegmentEncodingResult,
) {
    if (!Configs.PRINT_LOGS_CODING) {
        return
    }

    val L_dynamicDiapason = L.max() - L.min()

    val H_dynamicDiapason = listOf(
        A11result.encodedHaarResult.H.max(),
        A12result.encodedHaarResult.H.max(),
        A21result.encodedHaarResult.H.max(),
        A22result.encodedHaarResult.H.max(),
    ).max() -
            listOf(
                A11result.encodedHaarResult.H.min(),
                A12result.encodedHaarResult.H.min(),
                A21result.encodedHaarResult.H.min(),
                A22result.encodedHaarResult.H.min(),
            ).min()

    println()
    println("L_dynamicDiapason: $L_dynamicDiapason")
    println("H11_dynamicDiapason: ${A11result.encodedHaarResult.H.max() - A11result.encodedHaarResult.H.min()}")
    println("H12_dynamicDiapason: ${A12result.encodedHaarResult.H.max() - A12result.encodedHaarResult.H.min()}")
    println("H21_dynamicDiapason: ${A21result.encodedHaarResult.H.max() - A21result.encodedHaarResult.H.min()}")
    println("H22_dynamicDiapason: ${A22result.encodedHaarResult.H.max() - A22result.encodedHaarResult.H.min()}")
    println("H_dynamicDiapason: $H_dynamicDiapason")
}

data class SegmentEncodingResult(
    // bits quantity of codeL, A11result.codeH, A12result.codeH, A21result.codeH, A22result.codeH;
    val codesBits: Long,
    val additionalInfo: AdditionalInfo,
    val codeL: Double,
    val A11coding: MiniSegmentCodingResult,
    val A12coding: MiniSegmentCodingResult,
    val A21coding: MiniSegmentCodingResult,
    val A22coding: MiniSegmentCodingResult,
)

data class SegmentCodingResult(
    val segmentEncodingResult: SegmentEncodingResult,
    val decodedSegment: MultiArray<Int, D2>,
)

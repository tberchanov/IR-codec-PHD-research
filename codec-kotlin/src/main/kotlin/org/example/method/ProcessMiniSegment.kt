package org.example.method

import org.example.Configs
import org.example.method.quantization.MiniSegmentQuantizer
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import kotlin.math.abs
import kotlin.math.truncate

data class MiniSegmentCodingResult(
    val encodingResult: MiniSegmentEncodingResult,
    val decodedMiniSegment: MultiArray<Int, D2>,
)

/*
* code - calculated code on H Haar values
* minValue - min value in the mini segment. Needed for decoding from diff space.
* haarResult - Haar result in process of calculation.
* diffSpace - difference space that is used for Haar wavelet calculation
* */
data class MiniSegmentEncodingResult(
    val codeH: Double,
    val minValue: Double,
    val originalHaarResult: HaarResult,
    val encodedHaarResult: HaarResult,
    val diffSpace: List<Double>,
)

/*
* 1. Transforms `numbers` to diff space
* 2. Calculates Haar
* 3. Calculates code for H values from Haar
* */
private fun encodeMiniSegment(
    quantizer: MiniSegmentQuantizer,
    miniSegment: MultiArray<Int, D2>,
): MiniSegmentEncodingResult {
    val miniSegmentArray = miniSegment.iterator().asSequence().map { it.toLong() }.toList().toLongArray()

    val min = miniSegmentArray.min()

    val diffSpace = transferToDifferenceSpace(miniSegmentArray, min).map { it.toDouble() }
    if (Configs.PRINT_LOGS_CODING) {
        println("Difference space:")
        printMatrix(diffSpace.map { it.toInt() }, Configs.miniSegmentRowLength)
    }

    if (Configs.PRINT_LOGS_CODING) {
        println()
        println("=== Haar ===")
    }

    val haarResult = haarWavelet(diffSpace)
    val quantizedHaarResult = quantizer.quantize(haarResult)

    if (Configs.PRINT_LOGS_CODING) {
        println("Haar result: $haarResult")
        println("Quantized haar result: $quantizedHaarResult")
        println("============")
        println()
    }

    val hasQuantizationModifications = haarResult.H != quantizedHaarResult.H
    /*
    * Drop digits only if quantization is applied
    * */
    var miniSegmentHaarDroppedDigits = if (hasQuantizationModifications && Configs.DROP_HAAR_DIGITS) {
        dropDigitsForHaarResult(quantizedHaarResult)
    } else {
        quantizedHaarResult
    }

    if (Configs.PRINT_LOGS_CODING) {
        println("miniSegmentHaarDroppedDigits: $miniSegmentHaarDroppedDigits")
    }

    if (Configs.CODING_ENABLE_L_OPTIMIZATION) {
        miniSegmentHaarDroppedDigits = optimizeL(miniSegmentHaarDroppedDigits, quantizer)
    }

    val code = calculateCode(quantizedHaarResult.H)
    return MiniSegmentEncodingResult(
        codeH = code,
        minValue = min.toDouble(),
        originalHaarResult = haarResult,
        encodedHaarResult = miniSegmentHaarDroppedDigits,
        diffSpace = diffSpace
    )
}

private fun optimizeL(quantizedHaarResult: HaarResult, quantizer: MiniSegmentQuantizer): HaarResult {
    // Need to use dequantized high frequencies, to have greater subtraction.
    val dequantizedHaar = quantizer.dequantize(quantizedHaarResult)

    val optimizedL = dequantizedHaar.l - abs(dequantizedHaar.H.first())

    check(optimizedL >= 0.0) { "optimizedL: $optimizedL; Haar: $quantizedHaarResult!\nDequantized haar: $dequantizedHaar" }

    return quantizedHaarResult.copy(l = optimizedL)
}

private fun deoptimizeL(dequantizedHaarResult: HaarResult): HaarResult {
    val deoptimizedL = dequantizedHaarResult.l + abs(dequantizedHaarResult.H.first())
    return dequantizedHaarResult.copy(l = deoptimizedL)
}

private fun printMatrix(numbers: List<Any>, rowLength: Int) {
    numbers.forEachIndexed { index, any ->
        print("$any,  ")
        if ((index + 1) % rowLength == 0) {
            print("\n")
        }
    }
}

private fun decodeMiniSegment(
    quantizer: MiniSegmentQuantizer,
    encodingResult: MiniSegmentEncodingResult,
): D2Array<Int> {
    var dequantizedHaarResult = quantizer.dequantize(encodingResult.encodedHaarResult)

    if (Configs.CODING_ENABLE_L_OPTIMIZATION) {
        dequantizedHaarResult = deoptimizeL(dequantizedHaarResult)
    }

    val miniSegmentDecodedHaar = decodeHaarWavelet(dequantizedHaarResult.l, dequantizedHaarResult.H)

    val miniSegmentTransferedFromDiffSpace = transferFromDifferenceSpace(
        miniSegmentDecodedHaar.map { it.toLong() }.toLongArray(), encodingResult.minValue.toLong()
    )
    return mk.ndarray(miniSegmentTransferedFromDiffSpace).map { it.toInt() }.reshape(4, 4)
}

/*
* Returns values of the minisegment after diff-coding-decoding and haar wavelet (drop digits) coding-decoding
* */
fun calculateMiniSegmentCodingResult(
    quantizer: MiniSegmentQuantizer,
    miniSegment: MultiArray<Int, D2>,
): MiniSegmentCodingResult {
    val miniSegmentResult = encodeMiniSegment(quantizer, miniSegment)
    return MiniSegmentCodingResult(
        encodingResult = miniSegmentResult,
        decodedMiniSegment = decodeMiniSegment(quantizer, miniSegmentResult),
    )
}

private fun dropDigitsForHaarResult(haarResult: HaarResult): HaarResult {
    // TODO need to experiment what is better, `floor` or `truncate`
//    return HaarResult(truncate(haarResult.l), haarResult.H.map { truncate(it) })
    return HaarResult(truncate(haarResult.l), haarResult.H.map { truncate(it) })
}

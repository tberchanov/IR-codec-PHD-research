package org.example.method.metrics

import org.example.method.calculateMiniSegmentCodingResult
import org.example.method.quantization.MiniSegmentQuantizer
import org.example.utils.toLongArray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.toList

fun calculateMiniSegmentStdDev(
    quantizer: MiniSegmentQuantizer,
    miniSegment: MultiArray<Int, D2>,
): Double {
    val miniSegmentArray = miniSegment.iterator().asSequence().map { it.toLong() }.toList().toLongArray()

    val miniSegmentAfterHaarAndDiff = calculateMiniSegmentCodingResult(quantizer, miniSegment)

    return calculateStdDev(miniSegmentArray, miniSegmentAfterHaarAndDiff.decodedMiniSegment.toList().toLongArray())
}

fun calculateMiniSegmentPsnr(
    quantizer: MiniSegmentQuantizer,
    max: Long,
    miniSegment: MultiArray<Int, D2>,
): Double {
    val miniSegmentArray = miniSegment.iterator().asSequence().map { it.toLong() }.toList().toLongArray()

    val miniSegmentAfterHaarAndDiff = calculateMiniSegmentCodingResult(quantizer, miniSegment)

    return calculatePSNR(
        max,
        miniSegmentArray,
        miniSegmentAfterHaarAndDiff.decodedMiniSegment.toList().toLongArray(),
    )
}

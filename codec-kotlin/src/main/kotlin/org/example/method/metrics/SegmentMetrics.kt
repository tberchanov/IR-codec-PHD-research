package org.example.method.metrics

import org.example.method.quantization.MiniSegmentQuantizer
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get

fun calculateSegmentByMiniSegmentsStdDev(
    quantizer: MiniSegmentQuantizer,
    segment: MultiArray<Int, D2>,
): D2Array<Double> {
    val A11 = segment[0..3, 0..3]
    val A11StdDev = calculateMiniSegmentStdDev(quantizer, A11)

    val A12 = segment[4..7, 0..3]
    val A12StdDev = calculateMiniSegmentStdDev(quantizer, A12)

    val A21 = segment[0..3, 4..7]
    val A21StdDev = calculateMiniSegmentStdDev(quantizer, A21)

    val A22 = segment[4..7, 4..7]
    val A22StdDev = calculateMiniSegmentStdDev(quantizer, A22)

    return mk.ndarray(
        mk[
            mk[A11StdDev, A21StdDev],
            mk[A12StdDev, A22StdDev],
        ]
    )
}

fun calculateSegmentByMiniSegmentsPsnr(
    max: Long,
    quantizer: MiniSegmentQuantizer,
    segment: MultiArray<Int, D2>,
): D2Array<Double> {
    val A11 = segment[0..3, 0..3]
    val A11Psnr = calculateMiniSegmentPsnr(quantizer, max, A11)

    val A12 = segment[4..7, 0..3]
    val A12Psnr = calculateMiniSegmentPsnr(quantizer, max, A12)

    val A21 = segment[0..3, 4..7]
    val A21Psnr = calculateMiniSegmentPsnr(quantizer, max, A21)

    val A22 = segment[4..7, 4..7]
    val A22Psnr = calculateMiniSegmentPsnr(quantizer, max, A22)

    return mk.ndarray(
        mk[
            mk[A11Psnr, A21Psnr],
            mk[A12Psnr, A22Psnr],
        ]
    )
}

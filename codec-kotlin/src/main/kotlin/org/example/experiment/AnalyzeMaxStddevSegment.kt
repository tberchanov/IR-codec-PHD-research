package org.example.experiment

import org.example.Configs.SEGMENT_HEIGHT
import org.example.Configs.SEGMENT_WIDTH
import org.example.method.metrics.calculateStdDev
import org.example.utils.getMaxRowColumn
import org.example.utils.toLongArray
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set
import org.jetbrains.kotlinx.multik.ndarray.operations.toList

fun analyzeMaxStddevSegment(
    matrix16bit: NDArray<Int, D2>,
    matrix16bitDecoded: NDArray<Int, D2>,
    firstByteMatrix: NDArray<Int, D2>,
    firstByteMatrixDecoded: NDArray<Int, D2>,
    secondByteMatrix: NDArray<Int, D2>,
    secondByteMatrixDecoded: NDArray<Int, D2>,
) {
    val segmentsMatrixStdDev = mk.zeros<Double>(
        matrix16bit.shape[0] / SEGMENT_WIDTH,
        matrix16bit.shape[1] / SEGMENT_HEIGHT,
    )
    for (k: Int in 0..<matrix16bit.shape[0] step SEGMENT_WIDTH) {
        for (l: Int in 0..<matrix16bit.shape[1] step SEGMENT_HEIGHT) {
            segmentsMatrixStdDev[k / SEGMENT_WIDTH, l / SEGMENT_HEIGHT] = calculateStdDev(
                matrix16bit[k..(k + 7), l..(l + 7)].toList().toLongArray(),
                matrix16bitDecoded[k..(k + 7), l..(l + 7)].toList().toLongArray(),
            )

            matrix16bit[k..(k + 7), l..(l + 7)]
        }
    }
    val (x, y) = segmentsMatrixStdDev.getMaxRowColumn()
    println("16b stddev: ${segmentsMatrixStdDev[x, y]} at segment: $x, $y")
    println("==========")

    val row_start = x * 8
    val row_end = row_start + 8 - 1
    val col_start = y * 8
    val col_end = col_start + 8 - 1

    val stddev8bh = calculateStdDev(
        firstByteMatrix[row_start..row_end, col_start..col_end].toList().toLongArray(),
        firstByteMatrixDecoded[row_start..row_end, col_start..col_end].toList().toLongArray(),
    )
    val stddev8bl = calculateStdDev(
        secondByteMatrix[row_start..row_end, col_start..col_end].toList().toLongArray(),
        secondByteMatrixDecoded[row_start..row_end, col_start..col_end].toList().toLongArray(),
    )
    val stddev16b = calculateStdDev(
        matrix16bit[row_start..row_end, col_start..col_end].toList().toLongArray(),
        matrix16bitDecoded[row_start..row_end, col_start..col_end].toList().toLongArray(),
    )

    println("Segment: i: $x, j: $y")
    println("8bh stddev: $stddev8bh")
    println("8bl stddev: $stddev8bl")
    println("16b stddev: $stddev16b")

    println("==========")

    println("16b original segment: \n${matrix16bit[row_start..row_end, col_start..col_end]}")
    println("8bh original segment: \n${firstByteMatrix[row_start..row_end, col_start..col_end]}")
    println("8bl original segment: \n${secondByteMatrix[row_start..row_end, col_start..col_end]}")
    println()
    println("16b decoded segment: \n${matrix16bitDecoded[row_start..row_end, col_start..col_end]}")
    println("8bh decoded segment: \n${firstByteMatrixDecoded[row_start..row_end, col_start..col_end]}")
    println("8bl decoded segment: \n${secondByteMatrixDecoded[row_start..row_end, col_start..col_end]}")
}
package org.example.method.metrics

import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get

fun evaluateMatrixAvrgDiffCodingEfficiency(matrix: MultiArray<Int, D2>): Double {
    val values = mutableListOf<Double>()
    for (k: Int in 0..<matrix.shape[0] step 8) {
        for (l: Int in 0..<matrix.shape[1] step 8) {
            val segment = matrix[k..(k + 7), l..(l + 7)]
            values.add(evaluateSegmentAvrgDiffCodingEfficiency(segment))
        }
    }

    return values.average()
}

fun evaluateSegmentAvrgDiffCodingEfficiency(segment: MultiArray<Int, D2>): Double {
    val A11 = segment[0..3, 0..3]
    val resultA11 = evaluateDiffCodingEfficiency(A11)

    val A12 = segment[4..7, 0..3]
    val resultA12 = evaluateDiffCodingEfficiency(A12)

    val A21 = segment[0..3, 4..7]
    val resultA21 = evaluateDiffCodingEfficiency(A21)

    val A22 = segment[4..7, 4..7]
    val resultA22 = evaluateDiffCodingEfficiency(A22)

    return listOf(resultA11, resultA12, resultA21, resultA22).average()
}

fun evaluateDiffCodingEfficiency(group: MultiArray<Int, D2>): Double {
    val groupArray = group.iterator().asSequence().map { it.toLong() }.toMutableList()

    val minValue = groupArray.min()

    groupArray.remove(minValue)
    return groupArray.average() - minValue
}

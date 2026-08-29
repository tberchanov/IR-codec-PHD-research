package org.example.method.metrics

import org.example.Configs
import kotlin.math.*

fun calculateStdDev(list1: List<Double>, list2: List<Double>): Double {
    assert(list1.size == list2.size)

    var sum = 0.0
    list1.forEachIndexed { index, value1 ->
        sum += (value1 - list2[index]).pow(2.0)
    }
    return sqrt(sum / list1.size)
}


fun calculateStdDev(list1: LongArray, list2: LongArray): Double {
    val result =  sqrt(calculateMSE(list1, list2))
    return result
}

fun calculateMSE(list1: LongArray, list2: LongArray): Double {
    assert(list1.size == list2.size)

    var sum = 0.0
    list1.forEachIndexed { index, value1 ->
        sum += (value1.toDouble() - list2[index].toDouble()).pow(2.0)
    }
    val result = sum / list1.size
    return result
}

fun calculatePSNR(max: Long, list1: LongArray, list2: LongArray): Double {
    return 20.0 * log10(max / calculateStdDev(list1, list2))
}

fun calculateCompressionRateForImageMatrix(
    matrixShape: IntArray,
    bitsInCell: Int,
    compressedBitsQuantity: Long
): Double {
    val rawSize = matrixShape[0] * matrixShape[1] * bitsInCell

    return rawSize.toDouble() / compressedBitsQuantity
}

// Mean Standard Deviation
fun calculateMSD(numArray: DoubleArray): Double {
    var sum = 0.0
    var standardDeviation = 0.0

    for (num in numArray) {
        sum += num
    }

    val mean = sum / numArray.size

    for (num in numArray) {
        standardDeviation += (num - mean).pow(2.0)
    }

    return sqrt(standardDeviation / numArray.size)
}

/**
 * Calculates the total number of bits required to represent the given numbers.
 *
 * This function takes a variable number of `Long` numbers and calculates the total number of bits
 * required to represent each number using the binary logarithm (base 2). If the `log` parameter is set to `true`,
 * the function will print the calculated bits for each number.
 *
 * @param number A variable number of `Long` numbers to calculate the bits for.
 * @param log A boolean flag indicating whether to print the calculated bits. Default is `true`.
 * @return The total number of bits required to represent the given numbers.
 */
fun calculateBits(vararg number: Long, log: Boolean = true): Long {
    var result = 0L
    number.forEach {
        if (it != 0L) {
            result += ceil(log2(it.toDouble())).toInt()
        }
    }
    if (log) {
        if (Configs.PRINT_LOGS_CODING)
            println("Bits of ${number.contentToString()} is -> $result")
    }
    return result
}

/**
 * Calculates the total number of bits required to represent the given numbers.
 *
 * This function takes a variable number of `Double` numbers and calculates the total number of bits
 * required to represent each number using the binary logarithm (base 2). If the `log` parameter is set to `true`,
 * the function will print the calculated bits for each number.
 *
 * @param number A variable number of `Long` numbers to calculate the bits for.
 * @param log A boolean flag indicating whether to print the calculated bits. Default is `true`.
 * @return The total number of bits required to represent the given numbers.
 */
fun calculateBits(vararg number: Double, log: Boolean = true): Long {
    var result = 0L
    number.forEach {
        if (it != 0.0) {
            result += log2(it).toInt() + 1
        }
    }
    if (log) {
        if (Configs.PRINT_LOGS_CODING)
            println("Bits of ${number.contentToString()} is -> $result")
    }
    return result
}

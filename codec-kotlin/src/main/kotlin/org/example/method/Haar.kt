package org.example.method

import org.example.Configs
import java.util.*
import kotlin.math.absoluteValue
import kotlin.math.floor
import kotlin.math.max

/*
* l - last L value from Haar.
* H - H values from Haar.
* */
data class HaarResult(
    val l: Double,
    val H: List<Double>,
) {

    val allValues: List<Double> = H.toMutableList().apply { add(0, l) }
}

fun haarWavelet(numbers: List<Double>, h: List<Double> = emptyList(), i: Int = 1): HaarResult {
    // Print initial data. i = 0
    if (i == 1) {
        if (Configs.PRINT_LOGS_CODING) {
            println("i = 0")
            println("H0 = ${h.formatNumbers()} :${h.size}")
            println("L0 = ${numbers.formatNumbers()} :${numbers.size}")
        }
    }

    val halfSums = calculateHalfSums(numbers)
    val halfDiffs = calculateHalfDiffs(numbers)

    if (Configs.PRINT_LOGS_CODING) {
        println("i = $i")
        println("H$i = ${halfDiffs.formatNumbers()} :${halfDiffs.size}")
        println("L$i = ${halfSums.formatNumbers()} :${halfSums.size}")
    }

    return if (halfSums.size == 1) {
        if (Configs.PRINT_LOGS_CODING) {
            println("The last H: ${halfDiffs[0]}")
            println("The last L: ${halfSums[0]}")
        }
        HaarResult(l = halfSums[0], H = halfDiffs.toMutableList().apply { addAll(h) })
    } else {
        haarWavelet(halfSums, halfDiffs.toMutableList().apply { addAll(h) }, i + 1)
    }
}

private fun calculateHalfSums(numbers: List<Double>): List<Double> {
    val resultList = mutableListOf<Double>()
    for (i in 1 until numbers.size step 2) {
        resultList.add((numbers[i - 1] + numbers[i]) / 2.0)
    }
    return resultList
}

private fun calculateHalfDiffs(numbers: List<Double>): List<Double> {
    val resultList = mutableListOf<Double>()
    for (i in 1 until numbers.size step 2) {
        resultList.add((numbers[i] - numbers[i - 1]) / 2.0)
    }
    return resultList
}

private fun List<Double>.formatNumbers(): String {
    return joinToString(separator = "; ", prefix = "{ ", postfix = " }") {
        val afterDecimalPoint = it.absoluteValue - floor(it.absoluteValue)
        if (afterDecimalPoint == 0.0) {
            it.toInt().toString();
        } else {
            it.toString()
        }
    }
}

fun decodeHaarWavelet(l: Double, H: List<Double>): List<Double> {
    val hQueue: Queue<Double> = LinkedList(H)
    val L = mutableListOf(l)
    while (L.size != (H.size + 1)) {
        val lQueue: Queue<Double> = LinkedList(L)
        L.clear()

        while (lQueue.isNotEmpty()) {
            val currentL = lQueue.poll()
            val currentH = hQueue.poll()
            L.add(max(currentL - currentH, 0.0)) // negative value is not possible for images
            L.add(max(currentL + currentH, 0.0)) // negative value is not possible for images
        }
    }

    return L
}

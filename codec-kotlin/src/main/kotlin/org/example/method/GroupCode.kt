package org.example.method

import org.example.Configs
import kotlin.math.absoluteValue
import kotlin.math.floor
import kotlin.math.truncate

fun calculateCode(input: List<Double>): Double {

//    println("calculateCode input: $input")
    val numbers = input
        .map { it.absoluteValue }
        .map { truncate(it) }
//        .map { round(it) }
//    println("calculateCode modified input: $numbers")
    val max = numbers.max()

    var result = 0.0
    numbers.forEachIndexed { index, value ->
        result += value * Math.pow(max, (numbers.size - index - 1).toDouble())
    }

    if (Configs.PRINT_LOGS_CODING) {
        println("Max: $max")
        println("Code Result: $result")
    }
    return result
}

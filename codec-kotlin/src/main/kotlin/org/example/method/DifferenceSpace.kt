package org.example.method

import org.example.Configs

fun transferToDifferenceSpace(numbers: LongArray, min: Long): LongArray {
    if (Configs.TRANSFER_TO_DIFF_SPACE) {
        return numbers.map { it - min }.toLongArray()
    } else {
        return numbers
    }
}

fun transferFromDifferenceSpace(numbers: LongArray, min: Long): LongArray {
    if (Configs.TRANSFER_TO_DIFF_SPACE) {
        return numbers.map { it + min }.toLongArray()
    } else {
        return numbers
    }
}

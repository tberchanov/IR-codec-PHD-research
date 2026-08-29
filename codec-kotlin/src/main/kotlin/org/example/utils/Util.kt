package org.example.utils

import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.*
import org.jetbrains.kotlinx.multik.ndarray.operations.first
import org.jetbrains.kotlinx.multik.ndarray.operations.mapMultiIndexed
import java.awt.image.BufferedImage
import java.io.File
import java.util.Arrays
import javax.imageio.ImageIO
import kotlin.math.pow

object Util {
    fun getInt(arr: ByteArray, off: Int): Int {
        return arr[off].toInt() shl 8 and 0xFF00 or (arr[off + 1].toInt() and 0xFF)
    }

    fun next8(n: Int): Int {
        val bits = n and 7 // give us the distance to the previous 8
        return n + (8 - bits)
    }

    fun binaryToDecimal(binary: String): Int {
        val reversedDigits = binary.reversed().toCharArray().map { it.digitToInt() }
        var decimalNumber = 0
        var i = 0

        for (n in reversedDigits) {
            decimalNumber += (n * 2.0.pow(i)).toInt()
            ++i
        }
        return decimalNumber
    }

    /**
     * Combines two bytes into a single integer.
     *
     * For example if high = 128 and low = 232, the output will be 33000.
     *
     * @param high The high byte.
     * @param low The low byte.
     * @return The combined integer.
     */
    fun combineBytes(high: Int, low: Int): Int {
        return (high shl 8) or low
    }

    fun combineBytes(high: D2Array<Int>, low: D2Array<Int>): D2Array<Int> {
        return high.mapMultiIndexed { index, value -> combineBytes(value, low[index[0], index[1]]) }
    }

    fun extractBytes(value: Int): Pair<Int, Int> {
        val firstByte = (value shr 8) and 0xFF
        val secondByte = value and 0xFF
        return Pair(firstByte, secondByte)
    }
}

fun List<Int>.toLongArray(): LongArray {
    return this.map { it.toLong() }.toLongArray()
}

fun IntArray.toLongArray(): LongArray {
    return this.map { it.toLong() }.toLongArray()
}

fun <T : Number> D2Array<T>.getMaxRowColumn(): Pair<Int, Int> {
    var max = this.first()
    var row = 0
    var column = 0
    for (i in 0..<this.shape[0]) {
        for (j in 0..<this.shape[1]) {
            if (this[i, j] >= max) {
                max = this[i, j]
                row = i
                column = j
            }
        }
    }
    return row to column
}

fun writeMatrixAsPng8b(matrix: D2Array<Int>, picturePathPng: String) {
    writeMatrixAsPng(matrix, picturePathPng, BufferedImage.TYPE_BYTE_GRAY)
}

fun writeMatrixAsPng16b(matrix: D2Array<Int>, picturePathPng: String) {
    writeMatrixAsPng(matrix, picturePathPng, BufferedImage.TYPE_USHORT_GRAY)
}

fun writeMatrixAsPng(matrix: D2Array<Int>, picturePathPng: String, imageType: Int) {
    val bufferedImage = BufferedImage(matrix.shape[1], matrix.shape[0], imageType)
    for (y in 0 until matrix.shape[0]) {
        for (x in 0 until matrix.shape[1]) {
            val pixel = matrix[y, x]
            bufferedImage.raster.setSample(x, y, 0, pixel)
        }
    }
    ImageIO.write(bufferedImage, "png", File(picturePathPng))
}

fun sumMatrices(matrix1: D2Array<Double>, matrix2: D2Array<Double>): D2Array<Double> {
    check(matrix1.shape.contentEquals(matrix2.shape)) { "Matrices should have the same shape" }

    val result = mk.d2array(matrix1.shape[0], matrix1.shape[1]) { 0.0 }
    for (i in 0..<matrix1.shape[0]) {
        for (j in 0..<matrix1.shape[1]) {
            result[i, j] = matrix1[i, j] + matrix2[i, j]
        }
    }
    return result
}

fun readGrayscaleImageAs2DMatrix(filePath: String): NDArray<Int, D2> {
    val file = File(filePath)
    val bufferedImage: BufferedImage = ImageIO.read(file)
    val width = bufferedImage.width
    val height = bufferedImage.height
    val matrix = mk.d2array(height, width) { 0 }

    val raster = bufferedImage.raster
    for (y in 0..<height) {
        for (x in 0..<width) {
            val pixel = raster.getSample(x, y, 0)
            matrix[y, x] = pixel
        }
    }

    return matrix
}

fun percentageDifference(number1: Double, number2: Double): Double {
    val difference = number1 - number2
    val div = difference / number2
    return div * 100
}

fun main() {
    // === 128 x 128
    // ql12
//    val number1 = 7.412945734242005
//    val number2 = 7.454897053805028
    // Percentage Difference: 0.5659196905926476 %

    // nq
//    val number1 = 2.795248555159839
//    val number2 = 2.8043089891847366
    // 0.3241369719402126 %

    // === bigger picture
    // nq
//    val number1 = 4.096
//    val number2 = 4.121761006289308
    // 0.6289308176100559 %

    // ql12
    val number1 = 20.40348692403487
    val number2 = 20.739240506329114
//    1.6455696202531673 %

    val result = percentageDifference(number2, number1)
    println("Percentage Difference: $result%")
}
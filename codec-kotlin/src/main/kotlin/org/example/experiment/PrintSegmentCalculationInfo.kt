package org.example.experiment

import org.jetbrains.kotlinx.multik.api.mk
import org.example.method.*
import org.example.method.quantization.NoMiniSegmentQuantization
import org.example.utils.Paths
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.writeMatrixAsPng16b
import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.ndarray.data.*

fun main() {
    val picturePathPng = Paths.data("sample.png")

    val originalMatrix = readGrayscaleImageAs2DMatrix(picturePathPng)
    println("originalMatrix shape: ${originalMatrix.shape.joinToString()}")

    val matrix16bit = originalMatrix[24..31, 16..23]
    val codingResult = calculateImageWithByteSplitting(
        matrix16bit = matrix16bit,
        firstByteQuantizer = NoMiniSegmentQuantization,
        secondByteQuantizer = NoMiniSegmentQuantization,
    )

    val decoded = codingResult.decodedImage


    writeMatrixAsPng16b(convertToD2Array(matrix16bit), "cropped_seg_orig.png")
    writeMatrixAsPng16b(decoded, "cropped_seg_dec.png")

    println()
}

fun convertToD2Array(matrix: MultiArray<Int, D2>): D2Array<Int> {
    val rows = matrix.shape[0]
    val cols = matrix.shape[1]
    val arr =  mk.d2array(rows, cols) { 0 }

    for (i in 0..<rows) {
        for (j in 0..<cols) {
            arr[i, j] = matrix[i, j]
        }
    }
    return arr
}
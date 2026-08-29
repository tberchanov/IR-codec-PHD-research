package org.example.experiment

import org.example.utils.Paths
import org.example.Configs.MAX_16_BIT_VALUE
import org.example.Configs.MAX_8_BIT_VALUE
import org.example.data.imagesList
import org.example.method.quantization.NoMiniSegmentQuantization
import org.example.method.calculateImageCodingResult
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculatePSNR
import org.example.method.metrics.calculateStdDev
import org.example.utils.Util
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.toLongArray
import org.example.utils.writeMatrixAsPng16b
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.toList

fun main() {
//    println(extractBytes(31232))

    // # Mini segment test
//    val arrayMatrix = intArrayOf(
//        35, 136, 186, 177,
//        32, 222, 109, 208,
//        114, 86, 98, 157,
//        249, 0, 143, 51
//    )
//    val multiArray: MultiArray<Int, D2> = mk.d2array(
//        4, 4, { arrayMatrix[it] }
//    )
//    val result = calculateMiniSegmentAfterHaarAndDiff(multiArray)
//    println(result)
//    System.exit(0)


    imagesList()
//        .first { it.picturePathPng.contains("sample9.5073") }
        .first()
        .let { imageData ->
            val picturePathPng = imageData.picturePathPng

            val matrix16bit = readGrayscaleImageAs2DMatrix(picturePathPng)

            val firstByteMatrix = matrix16bit.map {
                Util.extractBytes(it).first
            }

            val secondByteMatrix = matrix16bit.map {
                Util.extractBytes(it).second
            }

            val firstByteMatrixCodingResult = calculateImageCodingResult(
                MAX_8_BIT_VALUE,
                NoMiniSegmentQuantization,
//                ConstantHighMiniSegmentQuantization,
                firstByteMatrix
            )
            val (
                firstByteMatrixStdDev,
                firstByteMatrixPsnr,
                firstByteMatrixTotalPsnr,
                firstByteMatrixTotalStdDev,
                firstByteMatrixDecoded,
            ) = firstByteMatrixCodingResult.compressionMetrics

            val secondByteMatrixCodingResult = calculateImageCodingResult(
                MAX_8_BIT_VALUE,
                NoMiniSegmentQuantization,
//                ConstantHighMiniSegmentQuantization,
                secondByteMatrix
            )
            val (
                secondByteMatrixStdDev,
                secondByteMatrixPsnr,
                secondByteMatrixTotalPsnr,
                secondByteMatrixTotalStdDev,
                secondByteMatrixDecoded,
            ) = secondByteMatrixCodingResult.compressionMetrics

            val matrix16bitDecoded = Util.combineBytes(firstByteMatrixDecoded, secondByteMatrixDecoded)

            val fullyDecodedOn2MatricesTotalPSNR = calculatePSNR(
                MAX_16_BIT_VALUE,
                matrix16bit.toList().toLongArray(),
                matrix16bitDecoded.toList().toLongArray(),
            )
            val fullyDecodedOn2MatricesTotalStdDev = calculateStdDev(
                matrix16bit.toList().toLongArray(),
                matrix16bitDecoded.toList().toLongArray(),
            )

            println()

            val firstByteMatrixCodesBits = firstByteMatrixCodingResult.codingData.codesBits
            val firstByteMatrixCR =
                calculateCompressionRateForImageMatrix(firstByteMatrix.shape, 8, firstByteMatrixCodesBits)

            val secondByteMatrixCodesBits = secondByteMatrixCodingResult.codingData.codesBits
            val secondByteMatrixCR =
                calculateCompressionRateForImageMatrix(secondByteMatrix.shape, 8, secondByteMatrixCodesBits)

            val matrix16bitDecodedCR = calculateCompressionRateForImageMatrix(
                matrix16bit.shape,
                16,
                firstByteMatrixCodesBits + secondByteMatrixCodesBits
            )

            logImageCompressionMetrics(
                firstByteMatrixCodesBits,
                firstByteMatrixCR,
                firstByteMatrixTotalPsnr,
                firstByteMatrixTotalStdDev,
                secondByteMatrixCodesBits,
                secondByteMatrixCR,
                secondByteMatrixTotalPsnr,
                secondByteMatrixTotalStdDev,
                matrix16bitDecodedCR,
                fullyDecodedOn2MatricesTotalPSNR,
                fullyDecodedOn2MatricesTotalStdDev,
            )

            val decodedPicturePath = "${picturePathPng}_decoded_16b.png"
            writeMatrixAsPng16b(matrix16bitDecoded, decodedPicturePath)

            mk.writeNPY("${picturePathPng}_decoded_16b.npy", matrix16bitDecoded)
            mk.writeNPY("${picturePathPng}_decoded_8bh.npy", firstByteMatrixDecoded)
            mk.writeNPY("${picturePathPng}_decoded_8bl.npy", secondByteMatrixDecoded)
        }
}

private fun logImageCompressionMetrics(
    firstByteMatrixCodesBits: Long,
    firstByteMatrixCR: Double,
    firstByteMatrixTotalPsnr: Double,
    firstByteMatrixTotalStdDev: Double,
    secondByteMatrixCodesBits: Long,
    secondByteMatrixCR: Double,
    secondByteMatrixTotalPsnr: Double,
    secondByteMatrixTotalStdDev: Double,
    matrix16bitDecodedCR: Double,
    fullyDecodedOn2MatricesTotalPSNR: Double,
    fullyDecodedOn2MatricesTotalStdDev: Double,
) {
    println("firstByteMatrix codes bits: $firstByteMatrixCodesBits")
    println("firstByteMatrix CR: $firstByteMatrixCR")
    println("firstByteMatrixTotalPsnr: $firstByteMatrixTotalPsnr")
    println("firstByteMatrixTotalStdDev: $firstByteMatrixTotalStdDev")
    println()

    println("secondByteMatrix codes bits: $secondByteMatrixCodesBits")
    println("secondByteMatrix CR: $secondByteMatrixCR")
    println("secondByteMatrixTotalPsnr: $secondByteMatrixTotalPsnr")
    println("secondByteMatrixTotalStdDev: $secondByteMatrixTotalStdDev")
    println()

    println("total CR on 16 bits: $matrix16bitDecodedCR")
    println("fullyDecodedOn2MatricesTotalPSNR: $fullyDecodedOn2MatricesTotalPSNR")
    println("fullyDecodedOn2MatricesTotalStdDev: $fullyDecodedOn2MatricesTotalStdDev")
}

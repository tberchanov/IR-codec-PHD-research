package org.example.experiment

import org.example.Configs
import org.example.method.SegmentCodingBits
import org.example.utils.Util
import org.example.data.imagesList
import org.example.utils.getByteBuffer
import org.jetbrains.kotlinx.multik.api.io.readRaw
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.example.method.*
import org.example.method.quantization.NoMiniSegmentQuantization

fun main() {
    Configs.PRINT_LOGS_CODING = false

//    val numberOfCores = Runtime.getRuntime().availableProcessors()
//    val threadPool = Executors.newFixedThreadPool(numberOfCores)

    imagesList()
        .filter { it.matrixPath.endsWith("Eq9BgitMvS.tiff.txt") }
        .map { imageData ->
//            threadPool.execute {
                val matrix =
                    mk.readRaw(fileName = imageData.matrixPath, dtype = imageData.dtype, dim = D1, delimiter = ' ')
                        .reshape(imageData.width, imageData.height)
                        .asType<Short>()

                val matrix16bit = matrix.map {
                    Util.getInt(it.getByteBuffer().array(), 0)
                }

                val firstByteMatrix = matrix.map {
                    it.getByteBuffer().array()[0].toInt() and 0xff
                }

                val secondByteMatrix = matrix.map {
                    it.getByteBuffer().array()[1].toInt() and 0xff
                }

                val compressionRatioMatrix_16b = buildCompressionRatioMatrix(matrix16bit, 16)
                val compressionRatioMatrix_8bh = buildCompressionRatioMatrix(firstByteMatrix, 8)
                val compressionRatioMatrix_8bl = buildCompressionRatioMatrix(secondByteMatrix, 8)

                mk.writeNPY("${imageData.matrixPath}_CR16b.npy", compressionRatioMatrix_16b)
                mk.writeNPY("${imageData.matrixPath}_CR8bh.npy", compressionRatioMatrix_8bh)
                mk.writeNPY("${imageData.matrixPath}_CR8bl.npy", compressionRatioMatrix_8bl)
            }
//        }

//    threadPool.shutdown()
//    val result = threadPool.awaitTermination(1, TimeUnit.DAYS)

//    println("ThreadPool finished: $result")
}

fun buildCompressionRatioMatrix(matrix: MultiArray<Int, D2>, bitsPerPixel: Int): D2Array<Double> {
    val segmentRawSize = 8.0 * 8.0 * bitsPerPixel

    val maxPossibleValue = when (bitsPerPixel) {
        8 -> Configs.MAX_8_BIT_VALUE
        16 -> Configs.MAX_16_BIT_VALUE
        else -> throw IllegalArgumentException("Unsupported bitsPerPixel: $bitsPerPixel")
    }
    val codingData = calculateImageCodingResult(maxPossibleValue, NoMiniSegmentQuantization, matrix)

    val segments: List<List<SegmentCodingBits>> = codingData.codingData.segments.map { it.toList() }

    val compressionRatioMatrix = segments.map {
        it.map { segment ->
            segmentRawSize / segment.segmentCodingResult.segmentEncodingResult.codesBits
        }
    }

    return mk.ndarray(compressionRatioMatrix)
}
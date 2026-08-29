@file:Suppress("UnusedImport")

package org.example.experiment

import org.jetbrains.kotlinx.multik.api.io.readRaw
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import java.io.File
import javax.imageio.ImageIO
import org.example.method.CodingData
import org.example.Configs
import org.example.utils.Util
import org.example.utils.getByteBuffer
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.example.method.*
import org.example.method.metrics.*
import org.example.method.quantization.NoMiniSegmentQuantization

private data class DataSetImageData(
    val tiffPath: String,
    val txtMatrixPath: String,
) {

    private val bufferedImage by lazy { ImageIO.read(File(tiffPath)) }

    val width by lazy { bufferedImage.width }

    val height by lazy { bufferedImage.height }
}

private data class CompressionData(
    val lowerBitsCompressionRate: Double,
    val higherBitsCompressionRate: Double,
    val firstByteMatrixCodingData: CodingData,
    val lastByteMatrixCodingData: CodingData,
)

fun main() {
    ImageIO.scanForPlugins()

    // The FLIR ADAS v2 dataset is not redistributable; download it first with
    // `python -m thermal_codec.data.download_flir_adas_dataset` and point
    // FLIR_ADAS_DIR at the extracted `images_thermal_train/analyticsData` folder.
    val dataSetFolder = System.getenv("FLIR_ADAS_DIR")
        ?: error("Set FLIR_ADAS_DIR to the FLIR ADAS v2 images_thermal_train/analyticsData directory")

    val images = File(dataSetFolder)
        .listFiles()
        ?.asSequence()
        ?.filter { it.isFile }
        ?.map { it.absolutePath }
        ?.filter { it.endsWith(".tiff") }
        ?.map {
            DataSetImageData(
                tiffPath = it,
                txtMatrixPath = "$it.txt",
            )
        }
        ?.toList()
        ?: emptyList()

    val imagesCR = CopyOnWriteArrayList<Pair<DataSetImageData, CompressionData>>()

    val numberOfCores = Runtime.getRuntime().availableProcessors()
    // Create a thread pool with a size equal to the number of CPU cores
    val threadPool = Executors.newFixedThreadPool(numberOfCores / 2)

    Configs.PRINT_LOGS_CODING = false

    images.forEach { image ->
        threadPool.execute {
            Thread.currentThread().priority = Thread.MAX_PRIORITY

            val matrix = mk.readRaw(
                fileName = image.txtMatrixPath,
                dtype = DataType.DoubleDataType,
                dim = D1,
                delimiter = ' ',
            )
                .reshape(image.width, image.height)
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

            val firstByteMatrixCodingBits = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                NoMiniSegmentQuantization,
                firstByteMatrix,
            )
            val secondByteMatrixCodingBits = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                NoMiniSegmentQuantization,
                secondByteMatrix,
            )

            val firstByteCompressionRate = calculateCompressionRateForImageMatrix(
                firstByteMatrix.shape,
                8,
//            firstByteMatrixCodingBits.codesBits + firstByteMatrixCodingBits.additionalInfoGroupsBits,
                firstByteMatrixCodingBits.codingData.codesBits,
            )
            val secondByteCompressionRate = calculateCompressionRateForImageMatrix(
                secondByteMatrix.shape,
                8,
//            secondByteMatrixCodingBits.codesBits + secondByteMatrixCodingBits.additionalInfoGroupsBits,
                secondByteMatrixCodingBits.codingData.codesBits,
            )

            imagesCR.add(
                image to CompressionData(
                    higherBitsCompressionRate = firstByteCompressionRate,
                    lowerBitsCompressionRate = secondByteCompressionRate,
                    firstByteMatrixCodingData = firstByteMatrixCodingBits.codingData,
                    lastByteMatrixCodingData = secondByteMatrixCodingBits.codingData,
                )
            )
        }
    }

    threadPool.shutdown()
    val result = threadPool.awaitTermination(1, TimeUnit.DAYS)

    println("ThreadPool finished: $result")

    println("Processed images: ${imagesCR.size}")

    val maxHigherBitsCompression = imagesCR.maxBy { it.second.higherBitsCompressionRate }
    val minHigherBitsCompression = imagesCR.minBy { it.second.higherBitsCompressionRate }
    val maxLowerBitsCompression = imagesCR.maxBy { it.second.lowerBitsCompressionRate }
    val minLowerBitsCompression = imagesCR.minBy { it.second.lowerBitsCompressionRate }

    println("Max higher bits compression rate: $maxHigherBitsCompression")
    println("Min higher bits compression rate: $minHigherBitsCompression")
    println("Max lower bits compression rate: $maxLowerBitsCompression")
    println("Min lower bits compression rate: $minLowerBitsCompression")
}

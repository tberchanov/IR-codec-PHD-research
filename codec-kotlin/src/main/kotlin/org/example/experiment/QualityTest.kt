package org.example.experiment

import org.example.utils.get16bitList
import org.jetbrains.kotlinx.multik.api.io.readNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import java.io.File
import java.lang.IllegalStateException
import java.nio.file.Files
import java.nio.file.Paths
import org.example.method.metrics.*

private val BEGINNING_NUMBER_REGEX = "^\\d+(?=_)".toRegex()

data class ImageQualityData(
    val compressedMatrixPath: String,
    val originalMatrixName: String,
    val quality: Double,
    val cr: Double,
    val stdDev: Double,
)

fun qualityTest(
    compressedMatricesDirPath: String,
    pictureExtension: String,
    getOriginalMatrixByName: (String) -> NDArray<Short, D2>,
): List<ImageQualityData> {
    val matricesFiles = File(compressedMatricesDirPath)
        .listFiles()
        ?.filter { it.absolutePath.endsWith(".npy") }
        ?: throw IllegalStateException("List files is not accessible!")

    println("matricesFiles size: ${matricesFiles.size}")

    return matricesFiles.map { compressedMatrixFile ->
        val quality = BEGINNING_NUMBER_REGEX.find(compressedMatrixFile.name)?.value?.toIntOrNull()
            ?: throw IllegalStateException("Cannot get quality!")

        // *.jp2.npy -> *.jp2
        val picturePath = compressedMatrixFile.absolutePath.removeSuffix(".npy")
        val pictureSize = Files.size(Paths.get(picturePath))
        val cr = calculateCompressionRateForImageMatrix(
            intArrayOf(128, 128), 16, pictureSize * 8,
        )

        // "0_sample.txt.jp2.npy" -> "sample.txt"
        val originalMatrixName = compressedMatrixFile.name
            .removeSuffix(".npy")
            .removeSuffix(pictureExtension)
            .removePrefix("${quality}_")

        val originalMatrix16BitList = getOriginalMatrixByName(originalMatrixName).get16bitList()

        val compressedMatrix16BitList = mk.readNPY<Short, D2>(compressedMatrixFile).get16bitList()

        val stdDev = calculateStdDev(compressedMatrix16BitList, originalMatrix16BitList)

        ImageQualityData(
            compressedMatrixPath = compressedMatrixFile.absolutePath,
            originalMatrixName = originalMatrixName,
            quality = quality.toDouble(),
            cr = cr,
            stdDev = stdDev,
        )
    }
}
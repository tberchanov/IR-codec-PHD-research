package org.example.experiment

import org.example.utils.Paths
import org.example.utils.Util
import org.jetbrains.kotlinx.multik.api.io.readNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.io.File
import java.nio.ByteBuffer
import org.example.method.*
import org.example.*
import org.example.method.quantization.NoMiniSegmentQuantization

fun main() {
    val inputFiles = File(Paths.python("OTIS_pictures_matrices")).listFiles()
    val outputDir = File("MatricesToBits_result")

    val nameToBitsMap = mutableMapOf<String, Long>()

    inputFiles?.forEach { matrixFile ->
        val matrix: NDArray<Short, D2> = mk.readNPY<Short, D2>(matrixFile.absoluteFile)

        val matrix16bit = matrix.map {
            val buffer = ByteBuffer.allocate(2)
            buffer.putShort(it)
            Util.getInt(buffer.array(), 0)
        }

        nameToBitsMap[matrixFile.name] = calculateImageCodingResult(
            Configs.MAX_16_BIT_VALUE,
            NoMiniSegmentQuantization,
            matrix16bit,
        ).codingData.codesBits
    }

    println("nameToBits: ${nameToBitsMap.toList().joinToString(separator = "\n")}")

    // TODO save nameToBitsMap to npy
}
package org.example.experiment

import org.jetbrains.kotlinx.multik.api.io.readNPY
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.io.File
import org.example.method.*
import org.example.method.quantization.MiniSegmentQuantizers
import org.example.method.quantization.NoMiniSegmentQuantization

/** Usage: pass a directory of `*.npy` matrices to write code-L masks for. */
fun main(args: Array<String>) {
    if (args.size != 1) {
        println("Usage: CodesMask <directory-of-npy-matrices>")
        return
    }
    storeAllCodeLMasks(args[0])
}

/*
* Generic T should correspond to Matrices data types
*
* 1. Converts all *.npy to code L masks
* 2. Store code L masks as codeL_*.npy
* */
fun storeAllCodeLMasks(pathToDir: String) {
    val npys = File(pathToDir).listFiles()
        ?.filter { it.name.endsWith(".npy") }
        ?: return

    npys.forEach { npyFile ->
        val matrix = mk.readNPY<Byte, D2>(npyFile)
            // Transform matrix values diapason. From -128..127 to 0..255
            .map {
                it.toUByte().toInt()
            }
        val codeLMask = getCodeLMask(matrix)
        mk.writeNPY(File(npyFile.absolutePath + ".codeLMask.npy"), codeLMask)
    }
}

fun convertToCodeLAndSave(matrix: MultiArray<Int, D2>, path: String) {
    val codeLMask = getCodeLMask(matrix)
    mk.writeNPY(File(path), codeLMask)
}

fun getCodeLMask(matrix: MultiArray<Int, D2>): D2Array<Double> {
    val codeLMask = Array(matrix.shape[0], init = { DoubleArray(matrix.shape[1]) })

    for (k: Int in 0..<matrix.shape[0] step 8) {
        for (l: Int in 0..<matrix.shape[1] step 8) {
            val segment = matrix[k..(k + 7), l..(l + 7)]
            println()
            val segmentK = k / 8
            val segmentL = l / 8
            println("calculateSegment[$segmentK][$segmentL]: \n$segment\n")

            val codeL = calculateSegmentCodingResult(
                MiniSegmentQuantizers.singleQuantizer(NoMiniSegmentQuantization),
                segment,
            ).segmentEncodingResult.codeL

            codeLMask.fill(codeL, k, l, k + 7, l + 7)
        }
    }

    return mk.ndarray(codeLMask)
}

fun getCodeHMask(matrix: MultiArray<Int, D2>): D2Array<Double> {
    val codeHMask = Array(matrix.shape[0], init = { DoubleArray(matrix.shape[1]) })

    for (k: Int in 0..<matrix.shape[0] step 8) {
        for (l: Int in 0..<matrix.shape[1] step 8) {
            val segment = matrix[k..(k + 7), l..(l + 7)]
            println()
            val segmentK = k / 8
            val segmentL = l / 8
            println("calculateSegment[$segmentK][$segmentL]: \n$segment\n")

            val segmentData = calculateSegmentCodingResult(
                MiniSegmentQuantizers.singleQuantizer(NoMiniSegmentQuantization),
                segment,
            )
            val codeHA11 = segmentData.segmentEncodingResult.A11coding.encodingResult.codeH
            val codeHA12 = segmentData.segmentEncodingResult.A12coding.encodingResult.codeH
            val codeHA21 = segmentData.segmentEncodingResult.A21coding.encodingResult.codeH
            val codeHA22 = segmentData.segmentEncodingResult.A22coding.encodingResult.codeH

            codeHMask.fill(codeHA11, k, l, k + 3, l + 3)
            codeHMask.fill(codeHA12, k + 4, l, k + 7, l + 4)
            codeHMask.fill(codeHA21, k, l + 4, k + 4, l + 7)
            codeHMask.fill(codeHA22, k + 4, l + 4, k + 7, l + 7)
        }
    }

    return mk.ndarray(codeHMask)
}

class CodesMaskCalculator(
    private val matrix: MultiArray<Int, D2>
) {
    fun getCodeLMask() = getCodeLMask(matrix)
    fun getCodeHMask() = getCodeHMask(matrix)
}
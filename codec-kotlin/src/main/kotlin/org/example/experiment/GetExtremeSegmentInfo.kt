package org.example.experiment

import org.example.utils.Util
import org.example.data.imagesList
import org.example.utils.Paths
import org.example.utils.getByteBuffer
import org.jetbrains.kotlinx.multik.api.io.readRaw
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.min
import java.io.File
import kotlin.math.floor
import org.example.method.*
import org.example.method.additionalInfo.*
import org.example.method.metrics.*
import org.example.method.quantization.MiniSegmentQuantizers
import org.example.method.quantization.NoMiniSegmentQuantization

/*
* 9 numbers + 60 bits for 1 segment 8x8
* */
fun getAdditionalInformationRawBits(pictureWidth: Int, pictureHeight: Int, pixelBitness: Long = 16): Long {
    val bitsPerSegment = pixelBitness * 9 + 60
    val segmentsQuantity = (pictureWidth * pictureHeight) / (8 * 8)
    return segmentsQuantity * bitsPerSegment
}

fun Array<DoubleArray>.fill(value: Double, fromX: Int, fromY: Int, toX: Int, toY: Int) {
    for (x in fromX..toX) {
        val row = this[x]
        for (y in fromY..toY) {
            row[y] = value
        }
    }
}

fun getExtremeSegmentKL(matrix: MultiArray<Int, D2>): Pair<Int, Int> {
    var maxCodingBits: Long = -1
    var maxCodingBitsKL: Pair<Int, Int> = -1 to -1

    val additionalInfoList = mutableListOf<AdditionalInfo>()
    for (k: Int in 0..<matrix.shape[0] step 8) {
        for (l: Int in 0..<matrix.shape[1] step 8) {
            val segment = matrix[k..(k + 7), l..(l + 7)]
            println()
            val segmentK = k / 8
            val segmentL = l / 8
            println("calculateSegment[$segmentK][$segmentL]: \n$segment\n")

            val segmentCodingResult = calculateSegmentCodingResult(
                MiniSegmentQuantizers.singleQuantizer(NoMiniSegmentQuantization),
                segment,
            )
            additionalInfoList.add(segmentCodingResult.segmentEncodingResult.additionalInfo)

            if (segmentCodingResult.segmentEncodingResult.codesBits > maxCodingBits) {
                maxCodingBits = segmentCodingResult.segmentEncodingResult.codesBits
                maxCodingBitsKL = segmentK to segmentL
            }
        }
    }

    println("Encoded groupped additional info bits: ${encodeHuffmanAdditionalInfoGroupsBits(additionalInfoList)}")
    println(
        "Encoded additionalInfoGroupsBitsBySegments: ${
            encodeHuffmanAdditionalInfoGroupsBitsBySegments(
                additionalInfoList
            )
        }"
    )

    return maxCodingBitsKL
}

// returns coding bits
fun getSegmentInfo(matrix: MultiArray<Int, D2>, k: Int, l: Int): Long {
    println(">>>> getSegmentInfo k = $k, l = $l")

    val kIndex = k * 8
    val lIndex = l * 8
    val segment = matrix[kIndex..(kIndex + 7), lIndex..(lIndex + 7)]

    println(segment)

    val A11 = segment[0..3, 0..3]
    println("A11:\n $A11")
    val A11result = calculateMiniSegmentCodingResult(NoMiniSegmentQuantization, A11)
    println()

    println()
    val A12 = segment[4..7, 0..3]
    println("A12: \n$A12")
    val A12result = calculateMiniSegmentCodingResult(NoMiniSegmentQuantization, A12)
    println()

    println()
    val A21 = segment[0..3, 4..7]
    println("A21: \n$A21")
    val A21result = calculateMiniSegmentCodingResult(NoMiniSegmentQuantization, A21)
    println()

    println()
    val A22 = segment[4..7, 4..7]
    println("A22: \n$A22")
    val A22result = calculateMiniSegmentCodingResult(NoMiniSegmentQuantization, A22)
    println()

    val L = listOf(
        A11result.encodingResult.encodedHaarResult.l,
        A12result.encodingResult.encodedHaarResult.l,
        A21result.encodingResult.encodedHaarResult.l,
        A22result.encodingResult.encodedHaarResult.l,
    )
    println("L: $L")
    val codeL = calculateCode(L)

    // FIXME Double -> Long conversion loses the fractional part
    val bits = calculateBits(
        codeL,
        A11result.encodingResult.codeH,
        A12result.encodingResult.codeH,
        A21result.encodingResult.codeH,
        A22result.encodingResult.codeH,
    )
    println("Bits for segment: $bits")
    println()

    println("=== Additional info ===")
    println("A11 min: ${A11.min()}")
    println("A12 min: ${A12.min()}")
    println("A21 min: ${A21.min()}")
    println("A22 min: ${A22.min()}")

    println()

    println("A11 H sign component: ${getSignsBits(A11result.encodingResult.encodedHaarResult.H)}")
    println("A12 H sign component: ${getSignsBits(A12result.encodingResult.encodedHaarResult.H)}")
    println("A21 H sign component: ${getSignsBits(A21result.encodingResult.encodedHaarResult.H)}")
    println("A22 H sign component: ${getSignsBits(A22result.encodingResult.encodedHaarResult.H)}")

    println()

    println("A11 H max floor: ${floor(A11result.encodingResult.encodedHaarResult.H.max())}")
    println("A12 H max floor: ${floor(A12result.encodingResult.encodedHaarResult.H.max())}")
    println("A21 H max floor: ${floor(A21result.encodingResult.encodedHaarResult.H.max())}")
    println("A22 H max floor: ${floor(A22result.encodingResult.encodedHaarResult.H.max())}")

    println("L max floor: ${floor(L.max())}")

//        ),
//            ).flatten(),
//        ).toIntArray(),

    return calculateBits(
        codeL,
        A11result.encodingResult.codeH,
        A12result.encodingResult.codeH,
        A21result.encodingResult.codeH,
        A22result.encodingResult.codeH,
    )
}

fun getExtremeSegmentInfo(matrix: MultiArray<Int, D2>): Long {
    val (extremeK, extremeL) = getExtremeSegmentKL(matrix)

    println("\n ### Extreme segment K = $extremeK, L = $extremeL ### \n")

    return getSegmentInfo(matrix, extremeK, extremeL)
}

fun main() {
    val sample = imagesList()[1]

    val matrix = mk.readRaw(
        fileName = File(Paths.dataDir, sample.matrixPath).absolutePath,
        dtype = sample.dtype,
        dim = D1,
        delimiter = ' '
    )
        .reshape(128, 128)
        .asType<Short>()

    // Transfrom matrix values diapason. From -32768..32767 to 0..65535
    val matrix16bit = matrix.map {
        Util.getInt(it.getByteBuffer().array(), 0)
    }

    val firstByteMatrix = matrix.map {
        it.getByteBuffer().array()[0].toInt() and 0xff
    }

    val secondByteMatrix = matrix.map {
        it.getByteBuffer().array()[1].toInt() and 0xff
    }

    // sample - 16 bit - 617
    // sample9.0 - 16 bit - 779

    // sample - 8 bit 1 - 91
    // sample9.0 - 8 bit 1 - 257

    // sample - 8 bit 2 - 434
    // sample9.0 - 8 bit 2 - 429
    getExtremeSegmentInfo(secondByteMatrix)

    println()
    val rawAdditionalInfo16bits = getAdditionalInformationRawBits(8, 8, 16)
    println("rawAdditionalInfo16bits: $rawAdditionalInfo16bits")
    val rawAdditionalInfo8bits = getAdditionalInformationRawBits(8, 8, 8)
    println("rawAdditionalInfo8bits: $rawAdditionalInfo8bits")

    // Raw 8x8x16: 1024
    // Raw 8x8x8: 512
}
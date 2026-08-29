package org.example.experiment

import org.example.utils.Paths
import org.example.utils.Util
import org.jetbrains.kotlinx.multik.api.io.readNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.*
import org.jetbrains.kotlinx.multik.ndarray.operations.*
import java.nio.ByteBuffer

fun main(args: Array<String>) {

    val l = longArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8)

    val s1 = mk.ndarray(l).reshape(4, 4)
    val s2 = mk.ndarray(l).reshape(4, 4).map { it + 1 }
    val s3 = mk.ndarray(l).reshape(4, 4).map { it + 2 }
    val s4 = mk.ndarray(l).reshape(4, 4).map { it + 3 }

    return;

//        28441, 28408, 28382, 28399, 28368, 28357, 28353, 28348,
//        28420, 28421, 28389, 28378, 28400, 28358, 28349, 28350,
//        28427, 28427, 28412, 28404, 28401, 28368, 28599, 28381,
//        28439, 28458, 28422, 28409, 28390, 28715, 28950, 28652,
//        28456, 28462, 28442, 28429, 28430, 28929, 25369, 28975,
//        28469, 28465, 28472, 28455, 28453, 28453, 28948, 28449,
//        28503, 28510, 28477, 28478, 28456, 28453, 28433, 28444,
//        28506, 28512, 28493, 28477, 28456, 28440, 28451, 28445,
//

    val path = Paths.data("sample16bit.npy")
    val matrix: NDArray<Short, D2> = mk.readNPY<Short, D2>(path)

    println("Max: ${matrix.max()}")
    println("Min: ${matrix.min()}")

    println("UShort conversion")
    val matrix16bit = matrix.map {
        val buffer = ByteBuffer.allocate(2)
        buffer.putShort(it)
        Util.getInt(buffer.array(), 0)
    }

    val firstByteMatrix = matrix.map {
        val buffer = ByteBuffer.allocate(2)
        buffer.putShort(it)
        buffer.array()[0].toInt() and 0xff
    }
    println("firstByteMatrix[0][0]: ${firstByteMatrix[0][0]}")

    val secondByteMatrix = matrix.map {
        val buffer = ByteBuffer.allocate(2)
        buffer.putShort(it)
        buffer.array()[1].toInt() and 0xff
    }
    println("secondByteMatrix[0][0]: ${secondByteMatrix[0][0]}")

    // TODO
//    SD - standard deviation (root-mean-square deviation),
//    coefficient per frame and per wavelet; keep negative values
//    10 frames
}

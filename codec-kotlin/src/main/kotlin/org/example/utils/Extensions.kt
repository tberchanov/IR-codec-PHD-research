package org.example.utils

import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import java.nio.ByteBuffer

fun Short.getByteBuffer(): ByteBuffer {
    val buffer = ByteBuffer.allocate(2)
    buffer.putShort(this)
    return buffer
}

fun Byte.getByteBuffer(): ByteBuffer {
    val buffer = ByteBuffer.allocate(1)
    buffer.put(this)
    return buffer
}

fun NDArray<Short, D2>.get16bitList(): List<Double> {
    val matrix16bit = this.map {
        Util.getInt(it.getByteBuffer().array(), 0)
    }
    return matrix16bit.iterator()
        .asSequence().map { it.toDouble() }.toList()
}
package org.example.method

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class HaarTest {

    @Test
    fun `haar transform of a constant signal has zero detail coefficients`() {
        val signal = List(8) { 100.0 }

        val result = haarWavelet(signal)

        assertEquals(100.0, result.l, TOLERANCE)
        assertTrue(result.H.all { abs(it) < TOLERANCE }, "constant signal must carry no detail: ${result.H}")
    }

    @Test
    fun `haar transform is lossless for a power-of-two length signal`() {
        val signal = listOf(35.0, 136.0, 186.0, 177.0, 32.0, 222.0, 109.0, 208.0)

        val result = haarWavelet(signal)
        val restored = decodeHaarWavelet(result.l, result.H)

        assertEquals(signal.size, restored.size)
        signal.forEachIndexed { index, expected ->
            assertEquals(expected, restored[index], TOLERANCE, "value at index $index")
        }
    }

    @Test
    fun `haar transform emits one approximation and n-1 detail coefficients`() {
        val signal = List(16) { it.toDouble() }

        val result = haarWavelet(signal)

        assertEquals(signal.size - 1, result.H.size)
        assertEquals(signal.size, result.allValues.size)
        assertEquals(result.l, result.allValues.first(), TOLERANCE)
    }

    @Test
    fun `decoding clamps to zero because pixel values are never negative`() {
        // The decoder is image-specific: it clamps reconstructed values at 0,
        // so a signal that would reconstruct negative is not round-trippable.
        val restored = decodeHaarWavelet(l = 0.0, H = listOf(10.0))

        assertEquals(listOf(0.0, 10.0), restored)
    }

    private companion object {
        const val TOLERANCE = 1e-9
    }
}

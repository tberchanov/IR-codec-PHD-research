package org.example.method.semantic

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set
import kotlin.test.Test
import kotlin.test.assertEquals

class ExclusionMapCalculationTest {

    @Test
    fun `fully non-informative map is excluded on a chessboard pattern`() {
        val informativenessMap = mk.zeros<Double>(8, 8)

        val mask = calculateExclusionMap(informativenessMap)

        // 4x4 exclusion segments over an 8x8 map -> a 2x2 grid of segments,
        // of which the two on the (segY + segX) even diagonal are excluded.
        assertEquals(1, mask[0, 0], "top-left segment is on the excluded diagonal")
        assertEquals(0, mask[0, 4], "top-right segment is kept")
        assertEquals(0, mask[4, 0], "bottom-left segment is kept")
        assertEquals(1, mask[4, 4], "bottom-right segment is on the excluded diagonal")
    }

    @Test
    fun `a segment carrying any informativeness is never excluded`() {
        val informativenessMap = mk.zeros<Double>(8, 8)
        // One informative pixel inside the otherwise-excludable top-left segment.
        informativenessMap[2, 2] = 1.0

        val mask = calculateExclusionMap(informativenessMap)

        for (i in 0 until 4) {
            for (j in 0 until 4) {
                assertEquals(0, mask[i, j], "pixel [$i, $j] must survive: its segment is informative")
            }
        }
        assertEquals(1, mask[4, 4], "the other diagonal segment is still excluded")
    }

    @Test
    fun `a fully informative map excludes nothing`() {
        val informativenessMap = mk.zeros<Double>(8, 8)
        for (i in 0 until 8) {
            for (j in 0 until 8) {
                informativenessMap[i, j] = 2.0
            }
        }

        val mask = calculateExclusionMap(informativenessMap)

        for (i in 0 until 8) {
            for (j in 0 until 8) {
                assertEquals(0, mask[i, j], "pixel [$i, $j] must survive")
            }
        }
    }

    @Test
    fun `exclusion mask keeps the shape of the informativeness map`() {
        val informativenessMap = mk.zeros<Double>(16, 12)

        val mask = calculateExclusionMap(informativenessMap)

        assertEquals(16, mask.shape[0])
        assertEquals(12, mask.shape[1])
    }
}

package org.example.method

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class HuffmanTest {

    @Test
    fun `huffman table covers every distinct symbol exactly once`() {
        val values = longArrayOf(1, 1, 1, 2, 2, 3, 4, 4, 4, 4)

        val table = HuffmanNode.composeTable(assertNotNull(HuffmanNode.encode(values)))

        assertEquals(values.toSet(), table.map { it.value }.toSet())
        assertEquals(table.map { it.value }.size, table.map { it.value }.toSet().size)
    }

    @Test
    fun `frequent symbols get codes no longer than rare ones`() {
        val values = longArrayOf(7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 9, 10)

        val table = HuffmanNode.composeTable(assertNotNull(HuffmanNode.encode(values)))
        val codeLengthBySymbol = table.associate { it.value to it.code.length }

        assertTrue(
            codeLengthBySymbol.getValue(7L) <= codeLengthBySymbol.getValue(10L),
            "the most frequent symbol must not get the longest code: $codeLengthBySymbol",
        )
    }

    @Test
    fun `huffman code is a prefix code`() {
        val values = longArrayOf(1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6)

        val codes = HuffmanNode.composeTable(assertNotNull(HuffmanNode.encode(values))).map { it.code }

        for (code in codes) {
            val prefixes = codes.filter { it != code && code.startsWith(it) }
            assertTrue(prefixes.isEmpty(), "code '$code' has prefix(es) $prefixes")
        }
    }

    @Test
    fun `encoded size never exceeds the fixed-length encoding of the same data`() {
        val values = longArrayOf(1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4)

        val result = HuffmanNode.calculateEncodedBits(values)

        // 4 distinct symbols would need 2 bits each with a fixed-length code.
        assertTrue(
            result.encodedBitsQuantity <= values.size * 2.0,
            "huffman used ${result.encodedBitsQuantity} bits, fixed-length would use ${values.size * 2}",
        )
        assertTrue(result.encodedBitsQuantity > 0.0)
    }
}

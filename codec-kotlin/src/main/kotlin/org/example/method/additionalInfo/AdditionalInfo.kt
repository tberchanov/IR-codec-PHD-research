package org.example.method.additionalInfo

import org.example.utils.Util
import org.example.method.HuffmanNode

/*
* minArr - array of min value of each mini segment
* maxAbsH - array of max absolute value from each mini segment
* maxL - max L value on values from each mini segment
* signComponents - numvers based on bits of sign components of H values
* */
data class AdditionalInfo(
    val minArr: IntArray,
    val maxAbsH: IntArray,
    val maxL: Int,
    val signComponents: IntArray
)

// NODE: maxL is out of scope of EncodedAdditionalInfo as it is one value per segment, so should be encoded per whole picture
data class EncodedAdditionalInfo(
    val minArr: HuffmanNode,
    val maxAbsH: HuffmanNode,
    val signComponents: HuffmanNode
)

/*
* take by `byBits` bits and convert them to dex ints
* */
fun calculateSignComponents(bits: List<Int>): List<Int> {
    val byBits = 3

    // bits quantity must be devided by `byBits`
    assert(bits.size % byBits == 0)

    val signComponents = mutableListOf<Int>()

    for (bit in bits.indices step byBits) {
        val bitsString = bits.subList(bit, bit + byBits).joinToString(separator = "")
        signComponents.add(Util.binaryToDecimal(bitsString))
    }

    return signComponents
}
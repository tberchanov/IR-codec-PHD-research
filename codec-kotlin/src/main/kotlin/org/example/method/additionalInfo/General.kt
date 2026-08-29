package org.example.method.additionalInfo

import org.example.method.HuffmanNode
import org.example.utils.toLongArray

fun createEncodedAdditionalInfo(additionalInfoList: List<AdditionalInfo>): EncodedAdditionalInfo {
    val maxL_List = mutableListOf<Int>()
    val maxAbsH_List = mutableListOf<Int>()
    val minArr_List = mutableListOf<Int>()
    val signComponents_List = mutableListOf<Int>()

    additionalInfoList.forEach { additionalInfo ->
        maxL_List.add(additionalInfo.maxL)
        maxAbsH_List.addAll(additionalInfo.maxAbsH.toList())
        minArr_List.addAll(additionalInfo.minArr.toList())
        signComponents_List.addAll(additionalInfo.signComponents.toList())
    }

    return EncodedAdditionalInfo(
        minArr = HuffmanNode.encode(minArr_List.toLongArray())!!,
        maxAbsH = HuffmanNode.encode(maxAbsH_List.toLongArray())!!,
        signComponents = HuffmanNode.encode(signComponents_List.toLongArray())!!,
    )
}

/**
 * Returns a list of sign bits for the given values.
 * Each value is mapped to 1 if it is negative, otherwise 0.
 *
 * @param values List of Double values to be evaluated.
 * @return List of Int where each element is 1 if the corresponding value is negative, otherwise 0.
 */
fun getSignsBits(values: List<Double>): List<Int> {
    return values.map { if (it < 0.0) 1 else 0 }
}

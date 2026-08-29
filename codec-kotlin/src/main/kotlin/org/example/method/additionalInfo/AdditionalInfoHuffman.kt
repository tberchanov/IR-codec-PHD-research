package org.example.method.additionalInfo

import org.example.method.HuffmanNode
import org.example.utils.toLongArray

fun encodeHuffmanAdditionalInfoGroupsBits(additionalInfoList: List<AdditionalInfo>): Long {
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

    val huffmanMaxL = HuffmanNode.calculateEncodedBits(maxL_List.toLongArray())
    val huffmanMaxAbsH = HuffmanNode.calculateEncodedBits(maxAbsH_List.toLongArray())
    val huffmanMinArr = HuffmanNode.calculateEncodedBits(minArr_List.toLongArray())
    val huffmanSignComponents = HuffmanNode.calculateEncodedBits(signComponents_List.toLongArray())

    // Assuming that max L is 16 bit
    val encodedMaxLWithTableBits = huffmanMaxL.encodedBitsQuantity + (huffmanMaxL.huffmanTable.size * 16)
    // Assuming that max abs H is 16 bit
    val encodedMaxAbsHWithTableBits = huffmanMaxAbsH.encodedBitsQuantity + (huffmanMaxAbsH.huffmanTable.size * 16)
    // Assuming that min is 16 bit
    val encodedMinArrHWithTableBits = huffmanMinArr.encodedBitsQuantity + (huffmanMinArr.huffmanTable.size * 16)
    // Assuming that sign component word is 5 bit
    val encodedSignComponentsHWithTableBits =
        huffmanSignComponents.encodedBitsQuantity + (huffmanSignComponents.huffmanTable.size * 5)

    return (encodedMaxLWithTableBits + encodedMaxAbsHWithTableBits + encodedMinArrHWithTableBits + encodedSignComponentsHWithTableBits).toLong()
}

fun encodeHuffmanAdditionalInfoGroupsBitsBySegments(additionalInfoList: List<AdditionalInfo>): Long {
    val maxL_List = mutableListOf<Int>()
    var maxAbsH_EncodedBits: Long = 0
    var minArr_EncodedBits: Long = 0
    var signComponents_EncodedBits: Long = 0

    var maxAbsH_TableBits: Long = 0
    var minArr_TableBits: Long = 0
    var signComponents_TableBits: Long = 0

    additionalInfoList.forEach { additionalInfo ->
        maxL_List.add(additionalInfo.maxL)
        val huffmanMaxAbsH = HuffmanNode.calculateEncodedBits(additionalInfo.maxAbsH.toLongArray())
        val huffmanMinArr = HuffmanNode.calculateEncodedBits(additionalInfo.minArr.toLongArray())
        val huffmanSignComponents = HuffmanNode.calculateEncodedBits(additionalInfo.signComponents.toLongArray())

        maxAbsH_EncodedBits += huffmanMaxAbsH.encodedBitsQuantity.toLong()
        minArr_EncodedBits += huffmanMinArr.encodedBitsQuantity.toLong()
        signComponents_EncodedBits += huffmanSignComponents.encodedBitsQuantity.toLong()

        // Assuming that max abs H is 16 bit
        maxAbsH_TableBits += huffmanMaxAbsH.huffmanTable.size * 16
        // Assuming that min is 16 bit
        minArr_TableBits += huffmanMinArr.huffmanTable.size * 16
        // Assuming that sign component word is 5 bit
        signComponents_TableBits += huffmanSignComponents.huffmanTable.size * 5
    }

    // Assuming that max L is 16 bit
    val huffmanMaxL = HuffmanNode.calculateEncodedBits(maxL_List.toLongArray())
    val encodedMaxLWithTableBits = (huffmanMaxL.encodedBitsQuantity + (huffmanMaxL.huffmanTable.size * 16)).toLong()

    return encodedMaxLWithTableBits +
            maxAbsH_EncodedBits +
            minArr_EncodedBits +
            signComponents_EncodedBits +
            maxAbsH_TableBits +
            minArr_TableBits +
            signComponents_TableBits
}

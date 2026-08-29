package org.example.method

import org.example.method.additionalInfo.EncodedAdditionalInfo
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.example.experiment.*

data class CodingData(
    val codesBits: Long,
    val additionalInfoGroupsBits: Long,
    val additionalInfoGroupsBitsBySegments: Long,
    val segments: Array<Array<SegmentCodingBits>>,
    val encodedMaxL: HuffmanNode,
    val totalEncodedAdditionalInfo: EncodedAdditionalInfo,
    val maskCode: CodesMaskCalculator,
)

data class SegmentCodingBits(
    val k: Int,
    val l: Int,
    val segmentCodingResult: SegmentCodingResult,
    val encodedAdditionalInfo: EncodedAdditionalInfo,
    val segmentValues: MultiArray<Int, D2>,
)
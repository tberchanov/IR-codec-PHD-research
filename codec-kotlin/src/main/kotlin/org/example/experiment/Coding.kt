package org.example.experiment

import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.mk
import org.example.method.*
import org.example.method.quantization.MiniSegmentQuantizers
import org.example.method.quantization.NoMiniSegmentQuantization

fun main() {

// 8x8x8 = 512

    // Segment
    // 8x8
    // Bits for CH = 153

//            10.0,
//            7.0,
//            0.0,
//            1.0,
//            0.0,
//            2.0,
//            0.0,
//            5.0,
//            0.0,
//            0.0,
//            1.0,
//            5.0,
//            12.0,
//            7.0,
//            1.0,
//            0.0
//        ).map { it + 163.0 }.toDoubleArray()
//            5.9375,
//            0.3125,
//            -1.375,
//            1.75,
//            -1.5,
//            3.25,
//            2.5,
//            -3.5,
//            -1.5,
//            0.5,
//            1.0,
//            2.5,
//            0.0,
//            2.0,
//            -2.5,
//            -0.5
//        ).map { it.absoluteValue }.toDoubleArray()
//            0.3125,
//            -1.375,
//            1.75,
//            -1.5,
//            3.25,
//            2.5,
//            -3.5,
//            -1.5,
//            0.5,
//            1.0,
//            2.5,
//            0.0,
//            2.0,
//            -2.5,
//            -0.5
//        ).map { it.absoluteValue }.toDoubleArray()

    val sampleSegment = listOf(
        173, 170, 168, 169, 171, 174, 175, 175,
        163, 165, 168, 173, 176, 174, 169, 165,
        165, 165, 168, 172, 175, 174, 170, 167,
        177, 172, 168, 167, 170, 174, 177, 178,
        176, 173, 169, 168, 171, 175, 177, 178,
        164, 166, 170, 176, 179, 177, 171, 166,
        162, 166, 172, 178, 181, 178, 170, 164,
        171, 171, 172, 175, 178, 179, 176, 173,
    )
    calculateSegmentCodingResult(
        MiniSegmentQuantizers.singleQuantizer(NoMiniSegmentQuantization),
        mk.d2array(8, 8) { i -> sampleSegment[i] },
    )

    // = = = == = = = = == = = = = = = = =
    // Mini segments

//     Dyn range: 14
////    Bits for CH(1,1) = 22
//            173, 170, 168, 169,
//            163, 165, 168, 173,
//            165, 165, 168, 172,
//            177, 172, 168, 167,

    // Example with sharp transitions
//                233, 220, 198, 169,
//                213, 205, 178, 173,
//                235, 250, 163, 152,
//                237, 212, 158, 3
//        ).code

//    Dyn range: 13
//    Bits for CH(1,2) = 27
//            171, 174, 175, 175,
//            176, 174, 169, 165,
//            175, 174, 170, 167,
//            170, 174, 177, 178,

//    Dyn range: 16
    // Bits for CH(2,1) = 31
//            176, 173, 169, 168,
//            164, 166, 170, 176,
//            162, 166, 172, 178,
//            171, 171, 172, 175,

//    Dyn range: 17
    // Bits for CH(2,1) = 34
//            171, 175, 177, 178,
//            179, 177, 171, 166,
//            181, 178, 170, 164,
//            178, 179, 176, 173

    // Account for the frequency pattern: subtract the corresponding high frequency
    // Not worth accounting for - the corresponding high-frequency values are too small
    // Bits for CL = 13

    // TOTAL bits quantity = 13 + 34 + 31 + 27 + 22 = 127
    // Raw size: 8 x 8 x 8 = 512

// = = = == = = = = == = = = = = = = =
    // = = = == = = = = == = = = = = = = =
    // Micro segments
//            173, 170, 168, 169,
//            163, 165, 168, 173,
//            165, 165, 168, 172,
//            177, 172, 168, 167

//    Bits for LH = 5
//                173, 170,
//                163, 165,

//    Bits for CH(1,1) = 3
//                168, 169,
//                168, 173,

//    Bits for CH(1,1) = 7

//    Bits for CH(1,1) = 4
//                168, 172,
//                168, 167

//    CH code for A(1,1) 4x4
//    CH bits = 24
//    CL bits = 9
//    total bits = 24 + 9 = 33

// = = = = = = = = = = = = =

//            176, 173, 169, 168,
//            164, 166, 170, 176,
//            162, 166, 172, 178,
//            171, 171, 172, 175,

//            176, 173,
//            164, 166,

//                169, 168,
//                170, 176,

//                162, 166,
//                171, 171,

//                172, 178,
//                172, 175,

    // CH bits = 25
    // CL bits = 10
    // total bits = 10 + 25 = 35
}

// 1 9 3 2 Original
// 5 2.5 | 4 -0.5
// 3.75 | -1.25
// =====
// 5 2.5
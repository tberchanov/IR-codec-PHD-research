package org.example.experiment

import org.example.Configs
import org.example.data.flirImages
import org.example.method.quantization.MiniSegmentQuantizer
import org.example.method.quantization.NoMiniSegmentQuantization
import org.example.method.calculateImageWithByteSplitting
import org.example.utils.percentageDifference
import java.io.File

fun main() {
    lOptimizationTest()
}

fun lOptimizationTest(): List<LOptimizationImageTest> {
    Configs.PRINT_LOGS_CODING = false

    val lOptimizationImageTests = mutableListOf<LOptimizationImageTest>()

//        .map { imageData ->
//            ).let(lOptimizationImageTests::add)

//                ).let(lOptimizationImageTests::add)

    flirImages.forEach { imagePath ->
        lOptimizationImageTest(
            picturePathPng = imagePath,
            label = "flir qn",
            firstByteQuantizer = NoMiniSegmentQuantization,
            secondByteQuantizer = NoMiniSegmentQuantization,
        ).let(lOptimizationImageTests::add)

//            ).let(lOptimizationImageTests::add)
    }

    lOptimizationImageTests.sortByDescending { it.lOptimizationBits }
    lOptimizationImageTests.forEach {
        println("${it.label}; ${it.lOptimizationBits}; ${File(it.picturePathPng).name}")
    }

    return lOptimizationImageTests
}

private fun lOptimizationImageTest(
    picturePathPng: String,
    label: String,
    firstByteQuantizer: MiniSegmentQuantizer,
    secondByteQuantizer: MiniSegmentQuantizer,
): LOptimizationImageTest {
    Configs.CODING_ENABLE_L_OPTIMIZATION = true
    val withLOptimizationResult = calculateImageWithByteSplitting(
        picturePathPng,
        firstByteQuantizer = firstByteQuantizer,
        secondByteQuantizer = secondByteQuantizer,
    )
    val withLOptimizationCR = withLOptimizationResult.fullyDecodedOn2MatricesCR

    Configs.CODING_ENABLE_L_OPTIMIZATION = false
    val noLOptimizationResult = calculateImageWithByteSplitting(
        picturePathPng,
        firstByteQuantizer = firstByteQuantizer,
        secondByteQuantizer = secondByteQuantizer,
    )
    val noLOptimizationCR = noLOptimizationResult.fullyDecodedOn2MatricesCR

    val withOptimizationBits = withLOptimizationResult.firstByteMatrixCodingResult.codingData.codesBits + withLOptimizationResult.secondByteMatrixCodingResult.codingData.codesBits
    val noOptimizationBits = noLOptimizationResult.firstByteMatrixCodingResult.codingData.codesBits + noLOptimizationResult.secondByteMatrixCodingResult.codingData.codesBits
    val lOptimizationBits = noOptimizationBits - withOptimizationBits

    return LOptimizationImageTest(
        picturePathPng = picturePathPng,
        label = label,
        withLOptimizationCR = withLOptimizationCR,
        noLOptimizationCR = noLOptimizationCR,
        crImprovementPercent = percentageDifference(withLOptimizationCR, noLOptimizationCR),
        lOptimizationBits = lOptimizationBits,
    )
}

data class LOptimizationImageTest(
    val picturePathPng: String,
    val label: String,
    val withLOptimizationCR: Double,
    val noLOptimizationCR: Double,
    val crImprovementPercent: Double,
    val lOptimizationBits: Long,
)
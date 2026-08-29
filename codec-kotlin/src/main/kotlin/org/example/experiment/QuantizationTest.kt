package org.example.experiment

import org.example.utils.Paths
import org.example.Configs
import org.example.Configs.MAX_16_BIT_VALUE
import org.example.Configs.MAX_8_BIT_VALUE
import org.example.data.*
import org.example.experiment.QuantizationTestConfig.printLogs
import org.example.method.*
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculatePSNR
import org.example.method.metrics.calculateStdDev
import org.example.method.quantization.HighMiniSegmentQuantization
import org.example.method.quantization.NoMiniSegmentQuantization
import org.example.utils.Util
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.toLongArray
import org.example.utils.writeMatrixAsPng16b
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.max
import org.jetbrains.kotlinx.multik.ndarray.operations.min
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import java.io.File

object QuantizationTestConfig {
    var writeOutputImages = true
    var printLogs = true
    var quantizationTestFolder = Paths.data("quantizationTest") + "/"
}

fun main() {
    Configs.PRINT_LOGS_CODING = false

//    writeQuantizationImageCodesMask()
//    System.exit(0)

    imagesList()
        .forEach { imageData ->
            imageQuantizationTest(imageData.picturePathPng)
        }

    flirImages.forEach { imagePath ->
        imageQuantizationTest(imagePath)
    }


//    val result = calculateImageWithByteSplitting(
////        picturePathPng = imagesList().first { it.picturePathPng.contains("sample9.2739.png") }.picturePathPng,
//        picturePathPng = flirImages.first { it.contains("QCQ8rJWEq9BgitMvS") },
//        firstByteQuantizer = NoMiniSegmentQuantization,
//        secondByteQuantizer = NoMiniSegmentQuantization,
//    )
//    println("max: ${result.decodedImage.max()}")
//    println("min: ${result.decodedImage.min()}")
}

data class ImageQuantizationMetrics(
    val firstByteQuantizationInfo: List<QuantizationItemInfo>,
    val secondByteQuantizationInfo: List<QuantizationItemInfo>,
)

data class QuantizationItemInfo(
    val quantizationCoefficient: Double,
    val psnr: Double,
    val stdDev: Double,
    val cr: Double,
)

fun calculateImageQuantizationMetrics(
    imageQuantizationResults: List<ImageQuantizationResult>,
): ImageQuantizationMetrics {
    val firstByteQuantizationInfo = mutableListOf<QuantizationItemInfo>()
    val secondByteQuantizationInfo = mutableListOf<QuantizationItemInfo>()

    imageQuantizationResults.forEach { imageQuantizationResult ->
        val firstByteQuantizer = imageQuantizationResult.firstByteMatrixQuantizer
        val secondByteQuantizer = imageQuantizationResult.secondByteMatrixQuantizer

        if (firstByteQuantizer.quantizationCoefficient != 1.0) { // first byte quantization enabled
            firstByteQuantizationInfo.add(
                QuantizationItemInfo(
                    quantizationCoefficient = firstByteQuantizer.quantizationCoefficient,
                    psnr = imageQuantizationResult.decoded16bPSNR,
                    stdDev = imageQuantizationResult.decoded16bStdDev,
                    cr = imageQuantizationResult.decoded16bCR,
                )
            )
        } else if (secondByteQuantizer.quantizationCoefficient != 1.0) { // second byte quantization enabled
            secondByteQuantizationInfo.add(
                QuantizationItemInfo(
                    quantizationCoefficient = secondByteQuantizer.quantizationCoefficient,
                    psnr = imageQuantizationResult.decoded16bPSNR,
                    stdDev = imageQuantizationResult.decoded16bStdDev,
                    cr = imageQuantizationResult.decoded16bCR,
                )
            )
        }
    }

    return ImageQuantizationMetrics(
        firstByteQuantizationInfo = firstByteQuantizationInfo,
        secondByteQuantizationInfo = secondByteQuantizationInfo,
    )
}

fun imageQuantizationTest(
    picturePathPng: String
): List<ImageQuantizationResult> {
    val quantizationResults = mutableListOf<ImageQuantizationResult>()

    imageQuantizationTest(
        picturePathPng = picturePathPng,
        firstByteMatrixQuantizer = NoMiniSegmentQuantization,
        secondByteMatrixQuantizer = NoMiniSegmentQuantization,
        quantizationLabel = "qn",
    ).also(quantizationResults::add)

    listOf(2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 100.0, 200.0)
        .forEach { quantizationCoefficient ->
            imageQuantizationTest(
                picturePathPng = picturePathPng,
                firstByteMatrixQuantizer = HighMiniSegmentQuantization(quantizationCoefficient),
                secondByteMatrixQuantizer = NoMiniSegmentQuantization,
                quantizationLabel = "qh$quantizationCoefficient",
            ).also(quantizationResults::add)

            imageQuantizationTest(
                picturePathPng = picturePathPng,
                firstByteMatrixQuantizer = NoMiniSegmentQuantization,
                secondByteMatrixQuantizer = HighMiniSegmentQuantization(quantizationCoefficient),
                quantizationLabel = "ql$quantizationCoefficient",
            ).also(quantizationResults::add)
        }

    return quantizationResults
}

private fun writeQuantizationImageCodesMask() {
    val picturePathPng = Paths.data("sample.png")

    imageQuantizationTest(
        picturePathPng = picturePathPng,
        firstByteMatrixQuantizer = HighMiniSegmentQuantization(8.0),
        secondByteMatrixQuantizer = NoMiniSegmentQuantization,
        quantizationLabel = "qh8.0",
    ).also { imageQuantizationResult ->
        val codeHMask = imageQuantizationResult.firstByteCodingResult.codingData.maskCode.getCodeHMask()
        mk.writeNPY(
            File(Paths.data("codeH_mask/cropped_qh8.0_codeHMask.npy")),
            codeHMask,
        )
    }

    imageQuantizationTest(
        picturePathPng = picturePathPng,
        firstByteMatrixQuantizer = HighMiniSegmentQuantization(12.0),
        secondByteMatrixQuantizer = NoMiniSegmentQuantization,
        quantizationLabel = "qh12.0",
    ).also { imageQuantizationResult ->
        val codeHMask = imageQuantizationResult.firstByteCodingResult.codingData.maskCode.getCodeHMask()
        mk.writeNPY(
            File(Paths.data("codeH_mask/cropped_qh12.0_codeHMask.npy")),
            codeHMask,
        )
    }
}

private fun imageQuantizationTest(
    picturePathPng: String,
    firstByteMatrixQuantizer: HighMiniSegmentQuantization,
    secondByteMatrixQuantizer: HighMiniSegmentQuantization,
    quantizationLabel: String,
): ImageQuantizationResult {
    val matrix16bit = readGrayscaleImageAs2DMatrix(picturePathPng)

    val firstByteMatrix = matrix16bit.map {
        Util.extractBytes(it).first
    }

    val secondByteMatrix = matrix16bit.map {
        Util.extractBytes(it).second
    }

    val firstByteMatrixCodingResult = calculateImageCodingResult(
        MAX_8_BIT_VALUE,
        firstByteMatrixQuantizer,
        firstByteMatrix,
    )
    val (
        firstByteMatrixStdDev,
        firstByteMatrixPsnr,
        firstByteMatrixTotalPsnr,
        firstByteMatrixTotalStdDev,
        firstByteMatrixDecoded,
    ) = firstByteMatrixCodingResult.compressionMetrics

    val secondByteMatrixCodingResult = calculateImageCodingResult(
        MAX_8_BIT_VALUE,
        secondByteMatrixQuantizer,
        secondByteMatrix,
    )
    val (
        secondByteMatrixStdDev,
        secondByteMatrixPsnr,
        secondByteMatrixTotalPsnr,
        secondByteMatrixTotalStdDev,
        secondByteMatrixDecoded,
    ) = secondByteMatrixCodingResult.compressionMetrics

    val matrix16bitDecoded = Util.combineBytes(firstByteMatrixDecoded, secondByteMatrixDecoded)

    val fullyDecodedOn2MatricesTotalPSNR = calculatePSNR(
        MAX_16_BIT_VALUE,
        matrix16bit.toList().toLongArray(),
        matrix16bitDecoded.toList().toLongArray(),
    )
    val fullyDecodedOn2MatricesTotalStdDev = calculateStdDev(
        matrix16bit.toList().toLongArray(),
        matrix16bitDecoded.toList().toLongArray(),
    )

    val firstByteMatrixCodesBits = firstByteMatrixCodingResult.codingData.codesBits
    val firstByteMatrixCR =
        calculateCompressionRateForImageMatrix(firstByteMatrix.shape, 8, firstByteMatrixCodesBits)

    val secondByteMatrixCodesBits = secondByteMatrixCodingResult.codingData.codesBits
    val secondByteMatrixCR =
        calculateCompressionRateForImageMatrix(secondByteMatrix.shape, 8, secondByteMatrixCodesBits)

    val matrix16bitDecodedCR = calculateCompressionRateForImageMatrix(
        matrix16bit.shape,
        16,
        firstByteMatrixCodesBits + secondByteMatrixCodesBits
    )

    val originalFileName = File(picturePathPng).name
    val decodedPicturePath = QuantizationTestConfig.quantizationTestFolder +
            originalFileName +
            "_decoded_16b_$quantizationLabel.png"

    if (QuantizationTestConfig.writeOutputImages) {
        writeMatrixAsPng16b(matrix16bitDecoded, decodedPicturePath)
    }

    val logs = logImageCompressionMetrics(
        decodedPicturePath,
        firstByteMatrixCodesBits,
        firstByteMatrixCR,
        firstByteMatrixTotalPsnr,
        firstByteMatrixTotalStdDev,
        secondByteMatrixCodesBits,
        secondByteMatrixCR,
        secondByteMatrixTotalPsnr,
        secondByteMatrixTotalStdDev,
        matrix16bitDecodedCR,
        fullyDecodedOn2MatricesTotalPSNR,
        fullyDecodedOn2MatricesTotalStdDev,
    )

    return ImageQuantizationResult(
        inputImage = picturePathPng,
        outputImage = decodedPicturePath,
        logs = logs,
        decoded16bPSNR = fullyDecodedOn2MatricesTotalPSNR,
        decoded16bStdDev = fullyDecodedOn2MatricesTotalStdDev,
        decoded16bCR = matrix16bitDecodedCR,
        firstByteCodingResult = firstByteMatrixCodingResult,
        secondByteCodingResult = secondByteMatrixCodingResult,
        firstByteMatrixQuantizer = firstByteMatrixQuantizer,
        secondByteMatrixQuantizer = secondByteMatrixQuantizer,
    )
}

private fun logImageCompressionMetrics(
    decodedPicturePath: String,
    firstByteMatrixCodesBits: Long,
    firstByteMatrixCR: Double,
    firstByteMatrixTotalPsnr: Double,
    firstByteMatrixTotalStdDev: Double,
    secondByteMatrixCodesBits: Long,
    secondByteMatrixCR: Double,
    secondByteMatrixTotalPsnr: Double,
    secondByteMatrixTotalStdDev: Double,
    matrix16bitDecodedCR: Double,
    fullyDecodedOn2MatricesTotalPSNR: Double,
    fullyDecodedOn2MatricesTotalStdDev: Double,
): String {

    val log = StringBuilder()

    log.appendLine("### $decodedPicturePath\n")

    log.appendLine("firstByteMatrix codes bits: $firstByteMatrixCodesBits")
    log.appendLine("firstByteMatrix CR: $firstByteMatrixCR")
    log.appendLine("firstByteMatrixTotalPsnr: $firstByteMatrixTotalPsnr")
    log.appendLine("firstByteMatrixTotalStdDev: $firstByteMatrixTotalStdDev\n")

    log.appendLine("secondByteMatrix codes bits: $secondByteMatrixCodesBits")
    log.appendLine("secondByteMatrix CR: $secondByteMatrixCR")
    log.appendLine("secondByteMatrixTotalPsnr: $secondByteMatrixTotalPsnr")
    log.appendLine("secondByteMatrixTotalStdDev: $secondByteMatrixTotalStdDev\n")

    log.appendLine("total CR on 16 bits: $matrix16bitDecodedCR")
    log.appendLine("fullyDecodedOn2MatricesTotalPSNR: $fullyDecodedOn2MatricesTotalPSNR")
    log.appendLine("fullyDecodedOn2MatricesTotalStdDev: $fullyDecodedOn2MatricesTotalStdDev")

    val logStr = log.toString()

    if (printLogs) {
        println(logStr)
    }

    return logStr
}

data class ImageQuantizationResult(
    val inputImage: String,
    val outputImage: String,
    val logs: String,
    val decoded16bPSNR: Double,
    val decoded16bStdDev: Double,
    val decoded16bCR: Double,
    val firstByteCodingResult: ImageCodingResult,
    val secondByteCodingResult: ImageCodingResult,
    val firstByteMatrixQuantizer: HighMiniSegmentQuantization,
    val secondByteMatrixQuantizer: HighMiniSegmentQuantization,
)

package org.example.experiment

import org.example.utils.Paths
import org.example.Configs
import org.example.method.calculateImageCodingResult
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculatePSNR
import org.example.method.metrics.calculateStdDev
import org.example.method.quantization.InformativenessMapQuantizerProvider
import org.example.method.quantization.NoQuantizerMiniSegmentProvider
import org.example.method.semantic.calculateExclusionMap
import org.example.utils.Util
import org.example.utils.Util.combineBytes
import org.example.utils.readGrayscaleImageAs2DMatrix
import org.example.utils.toLongArray
import org.example.utils.writeMatrixAsPng16b
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import java.io.File

// Shared result structure
data class RateDistortionResult(
    val significantInfoQuantizationCoefficient: Double,
    val notSignificantInfoQuantizationCoefficient: Double,
    val msbInformativenessThreshold: Double,
    val lsbInformativenessThreshold: Double,
    val totalCodingBits: Long,
    val compressionRate: Double,
    val psnr: Double,
    val rmsd: Double,
    val tag: String,
    val outputSubfolder: String,
)

// Test 1: Quantization-based rate-distortion test parameters
data class QuantizationRateDistortionParams(
    val imagePngPath: String,
    val outputPath: String,
    val msbInformativenessThreshold: Double = 80.0,
    val lsbInformativenessThreshold: Double = 90.0,
    val significantInfoQuantizationCoefficient: Double = 1.0,
    val notSignificantInfoQuantizationCoefficients: List<Double> = listOf(
        1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 10000.0
    ),
    val saveDecodedImages: Boolean = true,
)

// Test 2: Threshold-based rate-distortion test parameters
data class ThresholdRateDistortionParams(
    val imagePngPath: String,
    val outputPath: String,
    val significantInfoQuantizationCoefficient: Double = 1.0,
    val notSignificantInfoQuantizationCoefficient: Double = 10000.0,
    val msbInformativenessThresholds: List<Double> = listOf(70.0, 75.0, 80.0, 85.0, 90.0, 95.0),
    val lsbInformativenessThresholds: List<Double> = listOf(85.0, 90.0, 95.0, 99.0, 99.5, 99.9),
    val saveDecodedImages: Boolean = true,
)

/**
 * Helper function to generate tag/subfolder name for quantization test
 */
private fun generateQuantizationTag(notSignificantCoeff: Double): String {
    return if (notSignificantCoeff >= 1000) {
        "q${notSignificantCoeff.toInt()}"
    } else if (notSignificantCoeff >= 100) {
        "q${notSignificantCoeff.toInt()}"
    } else if (notSignificantCoeff % 1.0 == 0.0) {
        "q${notSignificantCoeff.toInt()}"
    } else {
        "q${notSignificantCoeff}"
    }
}

/**
 * Helper function to generate tag/subfolder name for threshold test
 */
private fun generateThresholdTag(msbThreshold: Double, lsbThreshold: Double): String {
    return "msb${msbThreshold}_lsb${lsbThreshold}"
}

/**
 * Test 1: Quantization-based Rate-Distortion Test
 * Varies quantization coefficients while keeping informativeness thresholds constant.
 */
fun quantizationRateDistortionTest(params: QuantizationRateDistortionParams) {
    val fileName = File(params.imagePngPath).nameWithoutExtension
    val imageMatrix16bit = readGrayscaleImageAs2DMatrix(params.imagePngPath)

    val firstByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).first
    }
    val secondByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).second
    }

    // Calculate informativeness map once (using fixed thresholds)
    fun calculateInformativenessMap(): D2Array<Double> {
        val initialExclusionConfig = Configs.NON_INF_MINISEGMENT_EXCLUSION
        Configs.NON_INF_MINISEGMENT_EXCLUSION = false

        val firstByteCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            NoQuantizerMiniSegmentProvider,
            firstByteMatrix,
        )
        val secondByteCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            NoQuantizerMiniSegmentProvider,
            secondByteMatrix,
        )
        val informativenessMap = org.example.method.semantic.calculateInformativenessMap(
            segmentsFB = firstByteCodingResult.codingData.segments,
            thresholdPercentileFB = params.msbInformativenessThreshold,
            segmentsSB = secondByteCodingResult.codingData.segments,
            thresholdPercentileSB = params.lsbInformativenessThreshold,
        )

        Configs.NON_INF_MINISEGMENT_EXCLUSION = initialExclusionConfig
        return informativenessMap
    }

    val generalInformativenessMap = calculateInformativenessMap()
    val exclusionMap = calculateExclusionMap(generalInformativenessMap)

    // Save informativeness map once at root level with threshold info in filename
    val informativenessMapTag = generateThresholdTag(
        params.msbInformativenessThreshold,
        params.lsbInformativenessThreshold
    )
    val informativenessMapFile = File(params.outputPath, "informativeness_map_$informativenessMapTag.npy")
    val outputDirFile = File(params.outputPath)
    if (!outputDirFile.exists()) {
        outputDirFile.mkdirs()
    }
    mk.writeNPY(informativenessMapFile, generalInformativenessMap)

    val results = mutableListOf<RateDistortionResult>()

    // Test each quantization coefficient
    params.notSignificantInfoQuantizationCoefficients.forEach { notSignificantCoeff ->
        val tag = generateQuantizationTag(notSignificantCoeff)
        val outputSubfolder = tag

        val informativenessMapQuantizerProvider = InformativenessMapQuantizerProvider(
            informativenessMap = generalInformativenessMap,
            significantInfoQuantizationCoefficient = params.significantInfoQuantizationCoefficient,
            notSignificantInfoQuantizationCoefficient = notSignificantCoeff,
        )

        val firstByteCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            informativenessMapQuantizerProvider,
            firstByteMatrix,
            exclusionMap = exclusionMap,
        )
        val secondByteCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            informativenessMapQuantizerProvider,
            secondByteMatrix,
            exclusionMap = exclusionMap,
        )
        val decoded16bMatrix = combineBytes(
            high = firstByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
            low = secondByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
        )
        val totalCodingBits =
            firstByteCodingResult.codingData.codesBits + secondByteCodingResult.codingData.codesBits

        val psnr = calculatePSNR(
            Configs.MAX_16_BIT_VALUE,
            imageMatrix16bit.toList().toLongArray(),
            decoded16bMatrix.toList().toLongArray()
        )
        val rmsd = calculateStdDev(
            imageMatrix16bit.toList().toLongArray(),
            decoded16bMatrix.toList().toLongArray()
        )
        val compressionRate = calculateCompressionRateForImageMatrix(
            imageMatrix16bit.shape,
            16,
            totalCodingBits,
        )

        // Save files in subfolder
        val outputTagDir = File(params.outputPath, outputSubfolder)
        if (!outputTagDir.exists()) {
            outputTagDir.mkdirs()
        }

        if (params.saveDecodedImages) {
            val decodedFile = File(outputTagDir, "$fileName.png")
            writeMatrixAsPng16b(decoded16bMatrix, decodedFile.absolutePath)
        }

        // Copy informativeness map to subfolder
        val informativenessMapInSubfolder = File(outputTagDir, "informativeness_map.npy")
        mk.writeNPY(informativenessMapInSubfolder, generalInformativenessMap)

        results.add(
            RateDistortionResult(
                significantInfoQuantizationCoefficient = params.significantInfoQuantizationCoefficient,
                notSignificantInfoQuantizationCoefficient = notSignificantCoeff,
                msbInformativenessThreshold = params.msbInformativenessThreshold,
                lsbInformativenessThreshold = params.lsbInformativenessThreshold,
                totalCodingBits = totalCodingBits,
                compressionRate = compressionRate,
                psnr = psnr,
                rmsd = rmsd,
                tag = tag,
                outputSubfolder = outputSubfolder,
            )
        )

        println("Quantization test: coeff=$notSignificantCoeff, CR=$compressionRate, PSNR=$psnr dB, RMSD=$rmsd")
    }

    // Save results to CSV
    saveRateDistortionCSV(results, "rate_distortion_quantization.csv", params.outputPath)
}

/**
 * Test 2: Threshold-based Rate-Distortion Test
 * Varies informativeness thresholds while keeping quantization coefficients constant.
 */
fun thresholdRateDistortionTest(params: ThresholdRateDistortionParams) {
    val fileName = File(params.imagePngPath).nameWithoutExtension
    val imageMatrix16bit = readGrayscaleImageAs2DMatrix(params.imagePngPath)

    val firstByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).first
    }
    val secondByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).second
    }

    val results = mutableListOf<RateDistortionResult>()

    // Test each threshold combination
    params.msbInformativenessThresholds.forEach { msbThreshold ->
        params.lsbInformativenessThresholds.forEach { lsbThreshold ->
            val tag = generateThresholdTag(msbThreshold, lsbThreshold)
            val outputSubfolder = tag

            // Calculate informativeness map for this threshold combination
            fun calculateInformativenessMap(): D2Array<Double> {
                val initialExclusionConfig = Configs.NON_INF_MINISEGMENT_EXCLUSION
                Configs.NON_INF_MINISEGMENT_EXCLUSION = false

                val firstByteCodingResult = calculateImageCodingResult(
                    Configs.MAX_8_BIT_VALUE,
                    NoQuantizerMiniSegmentProvider,
                    firstByteMatrix,
                )
                val secondByteCodingResult = calculateImageCodingResult(
                    Configs.MAX_8_BIT_VALUE,
                    NoQuantizerMiniSegmentProvider,
                    secondByteMatrix,
                )
                val informativenessMap = org.example.method.semantic.calculateInformativenessMap(
                    segmentsFB = firstByteCodingResult.codingData.segments,
                    thresholdPercentileFB = msbThreshold,
                    segmentsSB = secondByteCodingResult.codingData.segments,
                    thresholdPercentileSB = lsbThreshold,
                )

                Configs.NON_INF_MINISEGMENT_EXCLUSION = initialExclusionConfig
                return informativenessMap
            }

            val informativenessMap = calculateInformativenessMap()
            val exclusionMap = calculateExclusionMap(informativenessMap)

            val informativenessMapQuantizerProvider = InformativenessMapQuantizerProvider(
                informativenessMap = informativenessMap,
                significantInfoQuantizationCoefficient = params.significantInfoQuantizationCoefficient,
                notSignificantInfoQuantizationCoefficient = params.notSignificantInfoQuantizationCoefficient,
            )

            val firstByteCodingResult = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                informativenessMapQuantizerProvider,
                firstByteMatrix,
                exclusionMap = exclusionMap,
            )
            val secondByteCodingResult = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                informativenessMapQuantizerProvider,
                secondByteMatrix,
                exclusionMap = exclusionMap,
            )
            val decoded16bMatrix = combineBytes(
                high = firstByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
                low = secondByteCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
            )
            val totalCodingBits =
                firstByteCodingResult.codingData.codesBits + secondByteCodingResult.codingData.codesBits

            val psnr = calculatePSNR(
                Configs.MAX_16_BIT_VALUE,
                imageMatrix16bit.toList().toLongArray(),
                decoded16bMatrix.toList().toLongArray()
            )
            val rmsd = calculateStdDev(
                imageMatrix16bit.toList().toLongArray(),
                decoded16bMatrix.toList().toLongArray()
            )
            val compressionRate = calculateCompressionRateForImageMatrix(
                imageMatrix16bit.shape,
                16,
                totalCodingBits,
            )

            // Save files in subfolder
            val outputTagDir = File(params.outputPath, outputSubfolder)
            if (!outputTagDir.exists()) {
                outputTagDir.mkdirs()
            }

            if (params.saveDecodedImages) {
                val decodedFile = File(outputTagDir, "$fileName.png")
                writeMatrixAsPng16b(decoded16bMatrix, decodedFile.absolutePath)
            }

            // Save informativeness map in subfolder (unique for each threshold combination)
            val informativenessMapFile = File(outputTagDir, "informativeness_map.npy")
            mk.writeNPY(informativenessMapFile, informativenessMap)

            results.add(
                RateDistortionResult(
                    significantInfoQuantizationCoefficient = params.significantInfoQuantizationCoefficient,
                    notSignificantInfoQuantizationCoefficient = params.notSignificantInfoQuantizationCoefficient,
                    msbInformativenessThreshold = msbThreshold,
                    lsbInformativenessThreshold = lsbThreshold,
                    totalCodingBits = totalCodingBits,
                    compressionRate = compressionRate,
                    psnr = psnr,
                    rmsd = rmsd,
                    tag = tag,
                    outputSubfolder = outputSubfolder,
                )
            )

            println("Threshold test: msb=$msbThreshold, lsb=$lsbThreshold, CR=$compressionRate, PSNR=$psnr dB, RMSD=$rmsd")
        }
    }

    // Save results to CSV
    saveRateDistortionCSV(results, "rate_distortion_threshold.csv", params.outputPath)
}

/**
 * Shared CSV saving function for rate-distortion results
 */
fun saveRateDistortionCSV(results: List<RateDistortionResult>, csvFileName: String, dirPath: String) {
    val outputDir = File(dirPath)
    if (!outputDir.exists()) {
        outputDir.mkdirs()
    }

    val csvFile = File(outputDir, csvFileName)

    csvFile.bufferedWriter().use { writer ->
        // Write header
        writer.write("significantInfoQuantizationCoefficient,notSignificantInfoQuantizationCoefficient,msbInformativenessThreshold,lsbInformativenessThreshold,totalCodingBits,compressionRate,psnr,rmsd,tag,outputSubfolder")
        writer.newLine()

        // Write data rows
        results.forEach { result ->
            val row = listOf(
                result.significantInfoQuantizationCoefficient.toString(),
                result.notSignificantInfoQuantizationCoefficient.toString(),
                result.msbInformativenessThreshold.toString(),
                result.lsbInformativenessThreshold.toString(),
                result.totalCodingBits.toString(),
                result.compressionRate.toString(),
                result.psnr.toString(),
                result.rmsd.toString(),
                result.tag,
                result.outputSubfolder
            ).joinToString(",")

            writer.write(row)
            writer.newLine()
        }
    }

    println("Rate-distortion results saved to: ${csvFile.absolutePath}")
}

fun main() {
    Configs.PRINT_LOGS_CODING = false

    val imagePngPath = Paths.data("sample9.3758.png")
    val fileName = File(imagePngPath).nameWithoutExtension

    Configs.NON_INF_MINISEGMENT_EXCLUSION = true
    Configs.CODING_ENABLE_L_OPTIMIZATION = true

    // Test 1: Quantization-based rate-distortion test
//                1.0, 1.0001, 1.001, 1.01, 1.05, 1.1, 1.2, 1.5, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 10000.0
//            ),

    // Test 2: Threshold-based rate-distortion test
    thresholdRateDistortionTest(
        ThresholdRateDistortionParams(
            imagePngPath = imagePngPath,
            outputPath = Paths.data("rate_distortion_threshold/$fileName"),
            significantInfoQuantizationCoefficient = 1.0,
            notSignificantInfoQuantizationCoefficient = 10000.0,
            msbInformativenessThresholds = listOf(70.0, 75.0, 80.0, 85.0, 90.0, 95.0),
            lsbInformativenessThresholds = listOf(99.9, 99.9, 99.9, 99.9, 99.9, 99.9),
            saveDecodedImages = true,
        )
    )
}

package org.example.experiment

import org.example.utils.Paths
import org.example.Configs
import org.example.method.calculateImageCodingResult
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculatePSNR
import org.example.method.metrics.calculateStdDev
import org.example.method.quantization.InformativenessMapQuantizerProvider
import org.example.method.quantization.NoQuantizerMiniSegmentProvider
import org.example.method.quantization.NoQuantizerProvider
import org.example.method.semantic.calculateExclusionMap
import org.example.method.semantic.calculateInformativenessMap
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
import kotlin.Boolean

data class AblationEncodingResult(
    val totalCodingBits: Long,
    val decodedMatrix: D2Array<Int>,
)

data class ImageAblationTestParams(
    val imagePngPath: String,
    val outputPath: String,
    val msbInformativenessThreshold: Double,
    val lsbInformativenessThreshold: Double,
)

data class ImageAblationTestResult(
    val metrics: ImageAblationTestMetrics,
    val configuration: ImageAblationTestConfiguration,
    val tag: String,
)

data class ImageAblationTestMetrics(
    val compressionRate: Double,
    val psnr: Double,
    val rmsd: Double,
)

data class ImageAblationTestConfiguration(
    val bitsBifurcation: Boolean,
    val transferToDifferenceSpaces: Boolean,
    val lCorrection: Boolean,
    val adaptiveQuantization: Boolean,
    val minisegmentsExclusion: Boolean,
)

fun ablationExperiment(params: ImageAblationTestParams) {
    val fileName = File(params.imagePngPath).nameWithoutExtension
    val imageMatrix16bit = readGrayscaleImageAs2DMatrix(params.imagePngPath)

    val firstByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).first
    }
    val secondByteMatrix = imageMatrix16bit.map {
        Util.extractBytes(it).second
    }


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
        val informativenessMap = calculateInformativenessMap(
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
    val informativenessMapQuantizerProvider = InformativenessMapQuantizerProvider(
        informativenessMap = generalInformativenessMap,
        significantInfoQuantizationCoefficient = 1.0,
        notSignificantInfoQuantizationCoefficient = 10000.0,
    )


    fun performAblationTest(
        tag: String,
        ablationConfiguration: ImageAblationTestConfiguration
    ): ImageAblationTestMetrics {
        val initial_CODING_ENABLE_L_OPTIMIZATION = Configs.CODING_ENABLE_L_OPTIMIZATION
        val initial_TRANSFER_TO_DIFF_SPACE = Configs.TRANSFER_TO_DIFF_SPACE
        val initial_NON_INF_MINISEGMENT_EXCLUSION = Configs.NON_INF_MINISEGMENT_EXCLUSION

        Configs.CODING_ENABLE_L_OPTIMIZATION = ablationConfiguration.lCorrection
        Configs.TRANSFER_TO_DIFF_SPACE = ablationConfiguration.transferToDifferenceSpaces
        Configs.NON_INF_MINISEGMENT_EXCLUSION = ablationConfiguration.minisegmentsExclusion

        val quantizerProvider = if (ablationConfiguration.adaptiveQuantization) {
            informativenessMapQuantizerProvider
        } else {
            NoQuantizerProvider
        }

        val ablationEncodingResult: AblationEncodingResult = if (ablationConfiguration.bitsBifurcation) {
            val firstByteAblationCodingResult = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                quantizerProvider,
                firstByteMatrix,
                exclusionMap = exclusionMap,
            )
            val secondByteAblationCodingResult = calculateImageCodingResult(
                Configs.MAX_8_BIT_VALUE,
                quantizerProvider,
                secondByteMatrix,
                exclusionMap = exclusionMap,
            )
            val decoded16bMatrix = combineBytes(
                high = firstByteAblationCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
                low = secondByteAblationCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
            )
            val totalCodingBits =
                firstByteAblationCodingResult.codingData.codesBits + secondByteAblationCodingResult.codingData.codesBits
            AblationEncodingResult(totalCodingBits, decoded16bMatrix)
        } else {
            val ablationCodingResult = calculateImageCodingResult(
                Configs.MAX_16_BIT_VALUE,
                quantizerProvider,
                imageMatrix16bit,
                exclusionMap = exclusionMap,
            )
            AblationEncodingResult(
                ablationCodingResult.codingData.codesBits,
                ablationCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
            )
        }


        val outputTagDir = File(File(params.outputPath), tag)
        if (!outputTagDir.exists()) {
            outputTagDir.mkdirs()
        }
        val decodedFile = File(outputTagDir, "$fileName.png")
        val decoded16bMatrix = ablationEncodingResult.decodedMatrix

        writeMatrixAsPng16b(decoded16bMatrix, decodedFile.absolutePath)

        val informativenessMapFile = File(params.outputPath, "informativeness_map.npy")
        mk.writeNPY(informativenessMapFile, generalInformativenessMap,)

        Configs.CODING_ENABLE_L_OPTIMIZATION = initial_CODING_ENABLE_L_OPTIMIZATION
        Configs.TRANSFER_TO_DIFF_SPACE = initial_TRANSFER_TO_DIFF_SPACE
        Configs.NON_INF_MINISEGMENT_EXCLUSION = initial_NON_INF_MINISEGMENT_EXCLUSION

        val psnr = calculatePSNR(
            Configs.MAX_16_BIT_VALUE,
            imageMatrix16bit.toList().toLongArray(),
            decoded16bMatrix.toList().toLongArray()
        )
        val rmsd = calculateStdDev(imageMatrix16bit.toList().toLongArray(), decoded16bMatrix.toList().toLongArray())
        val compressionRatio = calculateCompressionRateForImageMatrix(
            imageMatrix16bit.shape,
            16,
            ablationEncodingResult.totalCodingBits,
        )

        return ImageAblationTestMetrics(
            compressionRate = compressionRatio,
            rmsd = rmsd,
            psnr = psnr,
        )
    }

    fun ImageAblationTestConfiguration.execute(tag: String): ImageAblationTestResult {
        val metrics = performAblationTest(tag, this)
        return ImageAblationTestResult(metrics, this, tag)
    }

    val ablationResult: List<ImageAblationTestResult> = listOf(
        ImageAblationTestConfiguration(
            bitsBifurcation = false,
            transferToDifferenceSpaces = false,
            lCorrection = false,
            adaptiveQuantization = false,
            minisegmentsExclusion = false,
        ).execute("nothing"),

        ImageAblationTestConfiguration(
            bitsBifurcation = true,
            transferToDifferenceSpaces = false,
            lCorrection = false,
            adaptiveQuantization = false,
            minisegmentsExclusion = false,
        ).execute("bifurcation"),

        ImageAblationTestConfiguration(
            bitsBifurcation = true,
            transferToDifferenceSpaces = true,
            lCorrection = false,
            adaptiveQuantization = false,
            minisegmentsExclusion = false,
        ).execute("diff"),

        ImageAblationTestConfiguration(
            bitsBifurcation = true,
            transferToDifferenceSpaces = true,
            lCorrection = true,
            adaptiveQuantization = false,
            minisegmentsExclusion = false,
        ).execute("lCorrection"),

        ImageAblationTestConfiguration(
            bitsBifurcation = true,
            transferToDifferenceSpaces = true,
            lCorrection = true,
            adaptiveQuantization = true,
            minisegmentsExclusion = false,
        ).execute("quantization"),

        ImageAblationTestConfiguration(
            bitsBifurcation = true,
            transferToDifferenceSpaces = true,
            lCorrection = true,
            adaptiveQuantization = true,
            minisegmentsExclusion = true,
        ).execute("exclusion"),
    )

    saveAblationResultCSV(ablationResult, params.outputPath)
}

fun saveAblationResultCSV(ablationResult: List<ImageAblationTestResult>, dirPath: String) {
    val outputDir = File(dirPath)
    if (!outputDir.exists()) {
        outputDir.mkdirs()
    }

    val csvFile = File(outputDir, "ablation_results.csv")

    csvFile.bufferedWriter().use { writer ->
        // Write header
        writer.write("tag,transferToDifferenceSpaces,lCorrection,adaptiveQuantization,minisegmentsExclusion,compressionRate,psnr,rmsd")
        writer.newLine()

        // Write data rows
        ablationResult.forEach { result ->
            val row = listOf(
                result.tag,
                result.configuration.transferToDifferenceSpaces.toString(),
                result.configuration.lCorrection.toString(),
                result.configuration.adaptiveQuantization.toString(),
                result.configuration.minisegmentsExclusion.toString(),
                result.metrics.compressionRate.toString(),
                result.metrics.psnr.toString(),
                result.metrics.rmsd.toString()
            ).joinToString(",")

            writer.write(row)
            writer.newLine()
        }
    }
}

fun main() {
    Configs.PRINT_LOGS_CODING = false

//    val imagePngPath = Paths.data("sample9.3758.png")
//    val imagePngPath = Paths.data("sample9.2739.png")
//    val imagePngPath = Paths.data("sample.png")
//    val imagePngPath = Paths.data("sample9.0.png")
//    val imagePngPath = Paths.data("sample9.5073.png")
//    val imagePngPath = Paths.python("16bit_converted/thermal_085.png")
//    val imagePngPath = Paths.python("16bit_converted/thermal_096.png")
//    val imagePngPath = Paths.python("16bit_converted/thermal_097.png")
    val imagePngPath = Paths.python("16bit_converted/thermal_098.png")

    val fileName = File(imagePngPath).nameWithoutExtension

    ablationExperiment(
        ImageAblationTestParams(
            imagePngPath = imagePngPath,
            outputPath = Paths.data("ablation/$fileName"),
            msbInformativenessThreshold = 80.0,
            lsbInformativenessThreshold = 99.8,
        )
    )
}

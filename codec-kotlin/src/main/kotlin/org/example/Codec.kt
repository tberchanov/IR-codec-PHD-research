package org.example

import org.example.method.*
import org.example.method.metrics.calculateCompressionRateForImageMatrix
import org.example.method.metrics.calculateMSE
import org.example.method.metrics.calculatePSNR
import org.example.method.quantization.*
import org.example.method.semantic.buildObjectInformativenessMap
import org.example.method.semantic.calculateExclusionMap
import org.example.method.semantic.calculateInformativenessMap
import org.example.method.semantic.calculateOriginalHighFrequenciesSum
import org.example.method.semantic.parseDetections
import org.example.utils.*
import org.example.utils.Util.combineBytes
import org.jetbrains.kotlinx.multik.api.io.writeNPY
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.average
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess

object Codec {
    fun doCoding(
        imagePngPath: String,
        outputPath: String,
        labelsPath: String = "",
        informativenessMapPath: String = "",
        firstByteInformThreshold: Double = 80.0,
        secondByteInformThreshold: Double = 99.0,
        significantInfoQuantizationCoefficient: Double = 1.0,
        notSignificantInfoQuantizationCoefficient: Double = 10000.0,
        objectInfoQuantizationCoefficient: Double = 1.0,
    ) {
        Configs.PRINT_LOGS_CODING = false
        Configs.DROP_HAAR_DIGITS = true
        Configs.NON_INF_MINISEGMENT_EXCLUSION = false

        val fileName = File(imagePngPath).nameWithoutExtension

        val imageMatrix16bit = readGrayscaleImageAs2DMatrix(imagePngPath)
        val firstByteMatrix = imageMatrix16bit.map {
            Util.extractBytes(it).first
        }
        val secondByteMatrix = imageMatrix16bit.map {
            Util.extractBytes(it).second
        }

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

        val generalInformativenessMap = calculateInformativenessMap(
            segmentsFB = firstByteCodingResult.codingData.segments,
            thresholdPercentileFB = firstByteInformThreshold,
            segmentsSB = secondByteCodingResult.codingData.segments,
            thresholdPercentileSB = secondByteInformThreshold,
        )

        val detections = parseDetections(labelsPath)
        val objectInformativenessMap = buildObjectInformativenessMap(
            generalInformativenessMap = generalInformativenessMap,
            detections = detections,
        )

        if (informativenessMapPath.isNotBlank()) {
            val informativenessMapFile = File(informativenessMapPath)
            val parentDir = informativenessMapFile.parentFile
            if (parentDir != null && !parentDir.exists()) {
                parentDir.mkdirs()
            }
            mk.writeNPY(informativenessMapFile, objectInformativenessMap)
        }

        val exclusionMap = calculateExclusionMap(generalInformativenessMap)

        Configs.NON_INF_MINISEGMENT_EXCLUSION = true
        val informativenessMapQuantizerProvider = InformativenessMapQuantizerProvider(
            informativenessMap = objectInformativenessMap,
            significantInfoQuantizationCoefficient = significantInfoQuantizationCoefficient,
            notSignificantInfoQuantizationCoefficient = notSignificantInfoQuantizationCoefficient,
            objectInfoQuantizationCoefficient = objectInfoQuantizationCoefficient,
        )
        val firstByteQuantCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            informativenessMapQuantizerProvider,
            firstByteMatrix,
            exclusionMap = exclusionMap,
        )
        val secondByteQuantCodingResult = calculateImageCodingResult(
            Configs.MAX_8_BIT_VALUE,
            informativenessMapQuantizerProvider,
            secondByteMatrix,
            exclusionMap = exclusionMap,
        )
        val decoded16bMatrix = combineBytes(
            high = firstByteQuantCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
            low = secondByteQuantCodingResult.compressionMetrics.resultMatrixAfterHaarAndDiff,
        )
        writeMatrixAsPng16b(decoded16bMatrix, outputPath)

        val totalCodingBits = firstByteQuantCodingResult.codingData.codesBits + secondByteQuantCodingResult.codingData.codesBits
        val compressionRatio = calculateCompressionRateForImageMatrix(imageMatrix16bit.shape, 16, totalCodingBits)
        println("Adaptive 16b CR: $compressionRatio")

        printMeanBitsPerSegmentType(
            objectInformativenessMap,
            firstByteQuantCodingResult.codingData,
            secondByteQuantCodingResult.codingData,
        )
    }

    private fun printMeanBitsPerSegmentType(
        informativenessMap: D2Array<Double>,
        firstByteCodingData: CodingData,
        secondByteCodingData: CodingData,
    ) {
        val segmentRows = informativenessMap.shape[0] / Configs.SEGMENT_WIDTH
        val segmentCols = informativenessMap.shape[1] / Configs.SEGMENT_HEIGHT

        val bitsByType = mutableMapOf(
            "noninformative" to mutableListOf<Long>(),
            "informative" to mutableListOf<Long>(),
            "objective" to mutableListOf<Long>(),
        )

        for (k in 0..<segmentRows) {
            for (l in 0..<segmentCols) {
                val pixelK = k * Configs.SEGMENT_WIDTH
                val pixelL = l * Configs.SEGMENT_HEIGHT
                val regionMean = informativenessMap[pixelK..(pixelK + 7), pixelL..(pixelL + 7)].average()

                val type = when {
                    regionMean < 0.5 -> "noninformative"
                    regionMean < 1.5 -> "informative"
                    else -> "objective"
                }

                val fbBits = firstByteCodingData.segments[k][l].segmentCodingResult.segmentEncodingResult.codesBits
                val sbBits = secondByteCodingData.segments[k][l].segmentCodingResult.segmentEncodingResult.codesBits
                bitsByType[type]!!.add(fbBits + sbBits)
            }
        }

        for ((type, bitsList) in bitsByType) {
            val count = bitsList.size
            val meanBits = if (count > 0) bitsList.average() else 0.0
            println("Mean bits per segment [$type]: %.2f (count: $count)".format(meanBits))
        }
    }
}

private fun printUsage() {
    println(
        """
        Usage:
          --image <path>          (required) Input 16-bit grayscale PNG image path
          --output <path>         (required) Output PNG path for the decoded 16-bit image
          --labels <path>         (optional) Path to labels/detections file
          --informativeness-map-path <path> (optional) Path where object informativeness map (.npy) will be saved
          --first-threshold <n>   (optional) First byte informativeness percentile threshold (default: 80.0)
          --second-threshold <n>  (optional) Second byte informativeness percentile threshold (default: 99.0)
          --sig-coeff <n>         (optional) Significant info quantization coefficient (default: 1.0)
          --nonsig-coeff <n>      (optional) Non-significant info quantization coefficient (default: 10000.0)
          --obj-coeff <n>         (optional) Object info quantization coefficient (default: 1.0)

        Example:
          java -jar app.jar \\
            --image /path/to/input.png \\
            --output /path/to/output.png \\
            --labels /path/to/labels.txt \\
            --first-threshold 80.0 \\
            --second-threshold 99.0
        """.trimIndent()
    )
}


/*
Example to run from CLI:
./gradlew run --args="\
--image ../analysis-python/16bit_converted/obj_thermal_088.png \
--output output.png \
--labels ../analysis-python/codec/obj_thermal_088/obj_thermal_088.txt \
--first-threshold 80.0 \
--second-threshold 99.0 \
--sig-coeff 100.0 \
--nonsig-coeff 10000.0 \
--obj-coeff 1.0"
 */
fun main(args: Array<String>) {
    if (args.isEmpty()) {
        System.err.println("Error: no arguments provided.")
        printUsage()
        exitProcess(1)
    }

    // Minimal long-flag parser: --flag value
    val parsedArgs = mutableMapOf<String, String>()
    var i = 0
    while (i < args.size) {
        val arg = args[i]
        if (arg.startsWith("--")) {
            val key = arg.removePrefix("--")

            // Special-case: allow `--labels` and `--informativeness-map-path` to have an empty string value,
            // i.e. be specified without an explicit value.
            if ((key == "labels" || key == "informativeness-map-path") && (i + 1 >= args.size || args[i + 1].startsWith("--"))) {
                parsedArgs[key] = ""
                i += 1
                continue
            }

            if (i + 1 >= args.size || args[i + 1].startsWith("--")) {
                System.err.println("Error: flag '$arg' requires a value.")
                printUsage()
                exitProcess(1)
            }
            parsedArgs[key] = args[i + 1]
            i += 2
        } else {
            System.err.println("Warning: ignoring unrecognized argument '$arg'.")
            i += 1
        }
    }

    val imagePath = parsedArgs["image"]
    val outputPath = parsedArgs["output"]

    if (imagePath.isNullOrBlank() || outputPath.isNullOrBlank()) {
        System.err.println("Error: both --image and --output must be provided.")
        printUsage()
        exitProcess(1)
    }

    val labelsPath = parsedArgs["labels"] ?: ""
    val informativenessMapPath = parsedArgs["informativeness-map-path"] ?: ""

    fun parseDoubleFlag(key: String, default: Double): Double {
        val value = parsedArgs[key] ?: return default
        return value.toDoubleOrNull() ?: run {
            System.err.println("Error: value '$value' for --$key is not a valid number.")
            exitProcess(1)
        }
    }

    val firstThreshold = parseDoubleFlag("first-threshold", 80.0)
    val secondThreshold = parseDoubleFlag("second-threshold", 99.0)
    val sigCoeff = parseDoubleFlag("sig-coeff", 1.0)
    val nonsigCoeff = parseDoubleFlag("nonsig-coeff", 10000.0)
    val objCoeff = parseDoubleFlag("obj-coeff", 1.0)

    try {
        Codec.doCoding(
            imagePngPath = imagePath,
            outputPath = outputPath,
            labelsPath = labelsPath,
            informativenessMapPath = informativenessMapPath,
            firstByteInformThreshold = firstThreshold,
            secondByteInformThreshold = secondThreshold,
            significantInfoQuantizationCoefficient = sigCoeff,
            notSignificantInfoQuantizationCoefficient = nonsigCoeff,
            objectInfoQuantizationCoefficient = objCoeff,
        )
    } catch (e: Exception) {
        System.err.println("Error while running Codec.doCoding: ${e.message}")
        e.printStackTrace()
        exitProcess(1)
    }

}
package org.example.method.quantization

import org.example.Configs
import org.example.method.HaarResult
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.average

interface QuantizerProvider {

    fun getQuantizersBySegmentKL(k: Int, l: Int): MiniSegmentQuantizers
}

object NoQuantizerMiniSegmentProvider : MiniSegmentQuantizer {
    override fun quantize(haarResult: HaarResult): HaarResult {
        return haarResult
    }

    override fun dequantize(haarResult: HaarResult): HaarResult {
        return haarResult
    }
}

object NoQuantizerProvider : QuantizerProvider {
    override fun getQuantizersBySegmentKL(
        k: Int,
        l: Int
    ): MiniSegmentQuantizers {
        return MiniSegmentQuantizers(
            NoQuantizerMiniSegmentProvider,
            NoQuantizerMiniSegmentProvider,
            NoQuantizerMiniSegmentProvider,
            NoQuantizerMiniSegmentProvider,
        )
    }
}

class SingleQuantizerProvider(
    private val quantizer: MiniSegmentQuantizer
) : QuantizerProvider {

    override fun getQuantizersBySegmentKL(k: Int, l: Int): MiniSegmentQuantizers {
        return MiniSegmentQuantizers(quantizer, quantizer, quantizer, quantizer)
    }
}

class HighFrequenciesQuantizerProvider(
    /*
    * Matrix, where each value corresponds to the pixel of the high frequencies sums of the mini segment
    * */
    private val highFrequencies: D2Array<Double>,
    private val thresholdPercent: Double, // 0..100
    private val significantInfoQuantizationCoefficient: Double,
    private val notSignificantInfoQuantizationCoefficient: Double,
) : QuantizerProvider {

    /*
    * For significant information less losses should be, so quantization coefficient should be less
    * */
    private val significantInfoQuantizer = HighMiniSegmentQuantization(significantInfoQuantizationCoefficient)

    /*
    * For not significant information more losses can be, so quantization coefficient should be more
     */
    private val notSignificantInfoQuantizer = HighMiniSegmentQuantization(notSignificantInfoQuantizationCoefficient)

    private val segmentQuantizersMatrix = Array(
        highFrequencies.shape[0] / Configs.SEGMENT_WIDTH,
        init = { Array<MiniSegmentQuantizers?>(highFrequencies.shape[1] / Configs.SEGMENT_HEIGHT, init = { null }) },
    )

    init {

        val thresholdValue = highFrequencies.percentile(thresholdPercent)

        for (k: Int in 0..<highFrequencies.shape[0] step Configs.SEGMENT_WIDTH) {
            for (l: Int in 0..<highFrequencies.shape[1] step Configs.SEGMENT_HEIGHT) {
                val segment = highFrequencies[k..(k + 7), l..(l + 7)]
                println()
                val segmentK = k / 8
                val segmentL = l / 8

                val miniSegmentA11 = segment[0..3, 0..3]
                // FIXME May be need to flip A12 and A21
                val miniSegmentA12 = segment[4..7, 0..4]
                val miniSegmentA21 = segment[0..4, 4..7]
                val miniSegmentA22 = segment[4..7, 4..7]

                val isA11significant = miniSegmentA11.average() > thresholdValue
                val isA12significant = miniSegmentA12.average() > thresholdValue
                val isA21significant = miniSegmentA21.average() > thresholdValue
                val isA22significant = miniSegmentA22.average() > thresholdValue

                val quantizerA11 = if (isA11significant) significantInfoQuantizer else notSignificantInfoQuantizer
                val quantizerA12 = if (isA12significant) significantInfoQuantizer else notSignificantInfoQuantizer
                val quantizerA21 = if (isA21significant) significantInfoQuantizer else notSignificantInfoQuantizer
                val quantizerA22 = if (isA22significant) significantInfoQuantizer else notSignificantInfoQuantizer

//                println("A11:")
//                println(miniSegmentA11)
//                println("A12:")
//                println(miniSegmentA12)
//                println("A21:")
//                println(miniSegmentA21)
//                println("A22:")
//                println(miniSegmentA22)

                val segmentQuantizers = MiniSegmentQuantizers(
                    quantizerA11 = quantizerA11,
                    quantizerA12 = quantizerA12,
                    quantizerA21 = quantizerA21,
                    quantizerA22 = quantizerA22,
                )
                segmentQuantizersMatrix[segmentK][segmentL] = segmentQuantizers
            }
        }
    }

    override fun getQuantizersBySegmentKL(k: Int, l: Int): MiniSegmentQuantizers {
        return segmentQuantizersMatrix[k][l] ?: error("Segment quantizers for k = $k, l = $l not found")
    }
}

class InformativenessMapQuantizerProvider(
    /*
    * Ternary map where:
    * 0 means not significant information,
    * 1 means significant information,
    * 2 means object information.
    * Shape corresponds to the whole image.
    * */
    private val informativenessMap: D2Array<Double>,
    private val significantInfoQuantizationCoefficient: Double,
    private val notSignificantInfoQuantizationCoefficient: Double,
    private val objectInfoQuantizationCoefficient: Double = significantInfoQuantizationCoefficient,
) : QuantizerProvider {

    /*
    * For significant information less losses should be, so quantization coefficient should be less
    * */
    private val significantInfoQuantizer = HighMiniSegmentQuantization(significantInfoQuantizationCoefficient)

    /*
    * For not significant information more losses can be, so quantization coefficient should be more
     */
    private val notSignificantInfoQuantizer = HighMiniSegmentQuantization(notSignificantInfoQuantizationCoefficient)

    /*
     * For object information the separate quantization coefficient is used.
     */
    private val objectInfoQuantizer = HighMiniSegmentQuantization(objectInfoQuantizationCoefficient)

    private val segmentQuantizersMatrix = Array(
        informativenessMap.shape[0] / Configs.SEGMENT_WIDTH,
        init = { Array<MiniSegmentQuantizers?>(informativenessMap.shape[1] / Configs.SEGMENT_HEIGHT, init = { null }) },
    )

    init {
        for (k: Int in 0..<informativenessMap.shape[0] step Configs.SEGMENT_WIDTH) {
            for (l: Int in 0..<informativenessMap.shape[1] step Configs.SEGMENT_HEIGHT) {
                val segment = informativenessMap[k..(k + 7), l..(l + 7)]
                val segmentK = k / Configs.SEGMENT_WIDTH
                val segmentL = l / Configs.SEGMENT_HEIGHT

                val miniSegmentA11 = segment[0..3, 0..3]
                val miniSegmentA12 = segment[4..7, 0..3]
                val miniSegmentA21 = segment[0..3, 4..7]
                val miniSegmentA22 = segment[4..7, 4..7]
                fun getQuantizerForMiniSegment(miniSegment: MultiArray<Double, D2>): MiniSegmentQuantizer {
                    val mean = miniSegment.average()
                    return when {
                        mean < 0.5 -> notSignificantInfoQuantizer
                        mean < 1.5 -> significantInfoQuantizer
                        else -> objectInfoQuantizer
                    }
                }

                val quantizerA11 = getQuantizerForMiniSegment(miniSegmentA11)
                val quantizerA12 = getQuantizerForMiniSegment(miniSegmentA12)
                val quantizerA21 = getQuantizerForMiniSegment(miniSegmentA21)
                val quantizerA22 = getQuantizerForMiniSegment(miniSegmentA22)

                val segmentQuantizers = MiniSegmentQuantizers(
                    quantizerA11 = quantizerA11,
                    quantizerA12 = quantizerA12,
                    quantizerA21 = quantizerA21,
                    quantizerA22 = quantizerA22,
                )
                segmentQuantizersMatrix[segmentK][segmentL] = segmentQuantizers
            }
        }
    }

    override fun getQuantizersBySegmentKL(k: Int, l: Int): MiniSegmentQuantizers {
        return segmentQuantizersMatrix[k][l] ?: error("Segment quantizers for k = $k, l = $l not found")
    }
}

/**
 * Calculates the percentile value for a given percent (0..100) in a D2Array<Double>.
 * Uses linear interpolation between closest ranks.
 * @param percent The percentile to compute (0..100)
 * @return The value at the given percentile
 */
fun D2Array<Double>.percentile(percent: Double): Double {
    require(percent in 0.0..100.0) { "Percent must be in [0, 100]" }
    val flat = this.iterator().asSequence().toList().sorted()
    if (flat.isEmpty()) return Double.NaN
    if (percent == 0.0) return flat.first()
    if (percent == 100.0) return flat.last()
    val rank = percent / 100.0 * (flat.size - 1)
    val lower = rank.toInt()
    val upper = lower + 1
    val weight = rank - lower
    return if (upper < flat.size) {
        flat[lower] * (1 - weight) + flat[upper] * weight
    } else {
        flat[lower]
    }
}

fun main() {
    // Generated D2Array<Double>
    val highFrequencies = mk.ndarray(
        arrayOf(
            doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
            doubleArrayOf(9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0),
            doubleArrayOf(17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0),
            doubleArrayOf(25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0),
            doubleArrayOf(33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0),
            doubleArrayOf(41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0),
            doubleArrayOf(49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0),
            doubleArrayOf(57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0),
            doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
            doubleArrayOf(9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0),
            doubleArrayOf(17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0),
            doubleArrayOf(25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0),
            doubleArrayOf(33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0),
            doubleArrayOf(41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0),
            doubleArrayOf(49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0),
            doubleArrayOf(57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0),
        )
    )

    HighFrequenciesQuantizerProvider(highFrequencies, 60.0, 0.0, 0.0)
}
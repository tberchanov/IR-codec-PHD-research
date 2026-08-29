package org.example.method.quantization

import org.example.method.HaarResult

data class MiniSegmentQuantizers(
    val quantizerA11: MiniSegmentQuantizer,
    val quantizerA12: MiniSegmentQuantizer,
    val quantizerA21: MiniSegmentQuantizer,
    val quantizerA22: MiniSegmentQuantizer,
) {

    companion object {
        fun singleQuantizer(quantizer: MiniSegmentQuantizer): MiniSegmentQuantizers {
            return MiniSegmentQuantizers(quantizer, quantizer, quantizer, quantizer)
        }
    }
}

interface MiniSegmentQuantizer {

    fun quantize(haarResult: HaarResult): HaarResult

    fun dequantize(haarResult: HaarResult): HaarResult
}

object NoMiniSegmentQuantization : HighMiniSegmentQuantization(1.0)

object ConstantHighMiniSegmentQuantization : MiniSegmentQuantizer {

    private const val QUANTIZATION_COEFFICIENT = 4.0

    override fun quantize(haarResult: HaarResult): HaarResult {
        return haarResult.copy(
            H = haarResult.H.map { it / QUANTIZATION_COEFFICIENT },
        )
    }

    override fun dequantize(haarResult: HaarResult): HaarResult {
        return haarResult.copy(H = haarResult.H.map { it * QUANTIZATION_COEFFICIENT })
    }
}

open class HighMiniSegmentQuantization(
    val quantizationCoefficient: Double,
) : MiniSegmentQuantizer {

    override fun quantize(haarResult: HaarResult): HaarResult {
        val originalH = haarResult.H
        val quantizedH = haarResult.H.map { it / quantizationCoefficient }
        return haarResult.copy(
            H = quantizedH,
        )
    }

    override fun dequantize(haarResult: HaarResult): HaarResult {
        return haarResult.copy(H = haarResult.H.map { it * quantizationCoefficient })
    }
}

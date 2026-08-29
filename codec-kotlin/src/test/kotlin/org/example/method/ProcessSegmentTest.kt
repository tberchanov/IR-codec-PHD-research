package org.example.method

import org.example.Configs
import org.example.method.quantization.MiniSegmentQuantizer
import org.example.method.quantization.MiniSegmentQuantizers
import org.example.method.quantization.SingleQuantizerProvider
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

class ProcessSegmentTest {

    @Test
    fun `test calculateSegmentCodingResult with diagonal segment and no quantization`() {
        // Create a no-quantization quantizer
        val noQuantizer = SingleQuantizerProvider(object : MiniSegmentQuantizer {
            override fun quantize(haarResult: HaarResult): HaarResult {
                return haarResult
            }

            override fun dequantize(haarResult: HaarResult): HaarResult {
                return haarResult
            }
        })

        // Create an 8x8 test segment with diagonal split:
        // Bottom left (A21, A22): 0 values
        // Top right (A11, A12): max 16-bit values (65535)
        val segment = createDiagonalTestSegment()

        // Temporarily disable configurations that cause precision loss for lossless testing
        val originalLogging = Configs.PRINT_LOGS_CODING
        val originalDropDigits = Configs.DROP_HAAR_DIGITS
        val originalExclusion = Configs.NON_INF_MINISEGMENT_EXCLUSION

        Configs.PRINT_LOGS_CODING = false
        Configs.DROP_HAAR_DIGITS = false  // Disable digit dropping for lossless test
        // This test calls calculateSegmentCodingResult without an exclusion map,
        // so mini-segment exclusion has to be off.
        Configs.NON_INF_MINISEGMENT_EXCLUSION = false

        try {
            // Call the function under test
            val result = calculateSegmentCodingResult(noQuantizer.getQuantizersBySegmentKL(0, 0), segment)

            // Verify the result structure
            assertNotNull(result)
            assertNotNull(result.segmentEncodingResult)
            assertNotNull(result.decodedSegment)

            // Verify the decoded segment has correct dimensions
            assertEquals(8, result.decodedSegment.shape[0])
            assertEquals(8, result.decodedSegment.shape[1])

            // Verify the encoding result contains all required components
            assertNotNull(result.segmentEncodingResult.A11coding)
            assertNotNull(result.segmentEncodingResult.A12coding)
            assertNotNull(result.segmentEncodingResult.A21coding)
            assertNotNull(result.segmentEncodingResult.A22coding)

            // Verify the additional info is properly calculated
            val additionalInfo = result.segmentEncodingResult.additionalInfo
            assertNotNull(additionalInfo)
            assertEquals(4, additionalInfo.minArr.size)
            assertEquals(4, additionalInfo.maxAbsH.size)
            // For 4x4 mini-segments, each produces 15 H values (16-1 from 1D Haar)
            // Total: 4 * 15 = 60 bits, grouped into groups of 3 = 20 components
            assertEquals(20, additionalInfo.signComponents.size)

            // THE MAIN TEST: Since no quantization occurs, the decoded result should be identical to input
            // This verifies that the encoding/decoding pipeline is lossless
            for (i in 0..7) {
                for (j in 0..7) {
                    assertEquals(
                        segment[i, j], 
                        result.decodedSegment[i, j], 
                        "Pixel at position [$i, $j] should be identical after encoding/decoding"
                    )
                }
            }

            // Verify that bits calculation produces a reasonable result
            assert(result.segmentEncodingResult.codesBits > 0)

            // Verify that codeL is calculated
            assert(result.segmentEncodingResult.codeL > 0.0)

        } finally {
            // Restore original configuration settings
            Configs.PRINT_LOGS_CODING = originalLogging
            Configs.DROP_HAAR_DIGITS = originalDropDigits
            Configs.NON_INF_MINISEGMENT_EXCLUSION = originalExclusion
        }
    }

    private fun createDiagonalTestSegment(): MultiArray<Int, D2> {
        val segment = mk.zeros<Int>(8, 8)
        
        // Fill the segment with diagonal pattern:
        // Values above the diagonal (including diagonal) are 65535
        // Values below the diagonal are 0
        
        val maxValue = 65535 // 16-bit max value
        
        for (i in 0..7) {
            for (j in 0..7) {
                if (j >= i) {
                    // Above or on diagonal: set to max value
                    segment[i, j] = maxValue
                } else {
                    // Below diagonal: set to 0
                    segment[i, j] = 0
                }
            }
        }
        
        return segment
    }
}

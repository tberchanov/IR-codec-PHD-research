package org.example.method.semantic

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set

fun calculateExclusionMap(
    informativenessMap: D2Array<Double>,
    exclusionSegmentHeight: Int = 4,
    exclusionSegmentWidth: Int = 4,
): D2Array<Int> {
    val rows = informativenessMap.shape[0]
    val cols = informativenessMap.shape[1]
    val mask = mk.zeros<Int>(rows, cols)
    
    val nSegmentsY = rows / exclusionSegmentHeight
    val nSegmentsX = cols / exclusionSegmentWidth
    
    for (segY in 0 until nSegmentsY) {
        for (segX in 0 until nSegmentsX) {
            val y0 = segY * exclusionSegmentHeight
            val y1 = y0 + exclusionSegmentHeight
            val x0 = segX * exclusionSegmentWidth
            val x1 = x0 + exclusionSegmentWidth
            
            // Extract segment
            val segment = informativenessMap[y0 until y1, x0 until x1]
            
            // Check if all values in the segment are 0.0 (not informative)
            var allZero = true
            for (i in 0 until exclusionSegmentHeight) {
                for (j in 0 until exclusionSegmentWidth) {
                    if (segment[i, j] != 0.0) {
                        allZero = false
                        break
                    }
                }
                if (!allZero) break
            }
            
            // Only exclude if all values are not informative (all 0.0) and chessboard pattern matches
            if (allZero && (segY + segX) % 2 == 0) {
                // Mark the entire segment as excluded (1.0)
                for (i in y0 until y1) {
                    for (j in x0 until x1) {
                        mask[i, j] = 1
                    }
                }
            }
        }
    }
    
    return mask
}
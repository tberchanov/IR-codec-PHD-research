package org.example.method

import org.example.Configs
import org.example.Configs.SEGMENT_HEIGHT
import org.example.Configs.SEGMENT_WIDTH
import org.example.method.MiniSegmentPosition.A11
import org.example.method.MiniSegmentPosition.A12
import org.example.method.MiniSegmentPosition.A21
import org.example.method.MiniSegmentPosition.A22
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.average

enum class MiniSegmentPosition {
    A11, A12, A21, A22
}

private data class MiniSegmentCoordinates(
    val fromX: Int,
    val toX: Int,
    val fromY: Int,
    val toY: Int,
)

fun retrieveMiniSegment(
    segment: MultiArray<Int, D2>,
    miniSegmentPosition: MiniSegmentPosition,
    segmentExclusionMap: MultiArray<Int, D2>? = null,
): MultiArray<Int, D2> {
    val miniSegmentCoordinates = when (miniSegmentPosition) {
        A11 -> MiniSegmentCoordinates(0, 3, 0, 3)
        A12 -> MiniSegmentCoordinates(4, 7, 0, 3)
        A21 -> MiniSegmentCoordinates(0, 3, 4, 7)
        A22 -> MiniSegmentCoordinates(4, 7, 4, 7)
    }

    val miniSegment = segment[miniSegmentCoordinates.fromX..miniSegmentCoordinates.toX,
        miniSegmentCoordinates.fromY..miniSegmentCoordinates.toY]

    return if (Configs.NON_INF_MINISEGMENT_EXCLUSION) {
        requireNotNull(segmentExclusionMap) {
            "segmentExclusionMap is required when Configs.NON_INF_MINISEGMENT_EXCLUSION is enabled"
        }
        val exclusionMiniSegment = segmentExclusionMap[miniSegmentCoordinates.fromX..miniSegmentCoordinates.toX,
            miniSegmentCoordinates.fromY..miniSegmentCoordinates.toY]
        val averageExclusion = exclusionMiniSegment.average()
        if (averageExclusion == 1.0) {
            mk.zeros<Int>(
                4,
                4,
            )
        } else if (averageExclusion == 0.0) {
            miniSegment
        } else {
            throw IllegalStateException("Unexpected exclusion matrix: $averageExclusion")
        }
    } else {
        miniSegment
    }
}
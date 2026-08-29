package org.example.data

import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import java.io.File
import javax.imageio.ImageIO

data class ImageData(
    val matrixPath: String,
    val picturePathPng: String,
    val matrixPathPng: String,
    val picturePathTiff: String,
    val matrixPathTiff: String,
    val picturePathJp2PIL: String,
    val matrixPathJp2PIL: String,
    val picturePathJxr: String,
    val matrixPathJxr: String,
    val picturePathJxl: String,
    val matrixPathJxl: String,
    val dtype: DataType,
    val codeLPathPicture: String
) {

    private val bufferedImage by lazy { ImageIO.read(File(picturePathPng)) }

    val width by lazy { bufferedImage.width }

    val height by lazy { bufferedImage.height }
}

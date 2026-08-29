package org.example.utils

import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

fun cropImage(imagePngPath: String, x: Int, y: Int, width: Int, height: Int, outputPath: String) {
    val file = File(imagePngPath)
    val bufferedImage: BufferedImage = ImageIO.read(file)
    val croppedImage = bufferedImage.getSubimage(x, y, width, height)
    ImageIO.write(croppedImage, "png", File(outputPath))
}

/** Usage: `cropImage <input.png> <x> <y> <width> <height> <output.png>` */
fun main(args: Array<String>) {
    if (args.size != 6) {
        println("Usage: cropImage <input.png> <x> <y> <width> <height> <output.png>")
        return
    }
    cropImage(args[0], args[1].toInt(), args[2].toInt(), args[3].toInt(), args[4].toInt(), args[5])
}

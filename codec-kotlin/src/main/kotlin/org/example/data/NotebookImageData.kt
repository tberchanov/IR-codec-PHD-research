package org.example.data

import org.example.utils.Paths
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import java.io.File

/**
 * 16-bit FLIR ADAS v2 frames used by the dataset-wide experiments.
 *
 * The Teledyne FLIR Free ADAS Thermal Dataset is licensed for non-commercial
 * research use and may not be redistributed, so it is not part of this
 * repository. Download it with
 * `python -m thermal_codec.data.download_flir_adas_dataset`, then point
 * `FLIR_ADAS_DIR` at a directory of 16-bit frames. Experiments skip their FLIR
 * pass while the variable is unset.
 */
val flirImages: List<String>
    get() = System.getenv("FLIR_ADAS_DIR")
        ?.let { dir ->
            File(dir).listFiles()
                ?.filter { it.isFile && it.name.endsWith(".png") }
                ?.map { it.absolutePath }
                ?.sorted()
        }
        .orEmpty()

fun imagesList(filesDirPath: String = Paths.dataDir) = listOf(
    ImageData(
        matrixPath = "$filesDirPath/sample.txt",
        picturePathPng = "$filesDirPath/sample.png",
        matrixPathPng = "$filesDirPath/16bit_png_samples/sample.png.npy",
        picturePathTiff = "$filesDirPath/sample.txt.tiff",
        matrixPathTiff = "$filesDirPath/16bit_tiff_samples/sample.tiff.npy",
        picturePathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample.jp2",
        matrixPathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample.jp2.npy",
        picturePathJxr = "$filesDirPath/16bit_jxr_samples/sample.txt.jxr",
        matrixPathJxr = "$filesDirPath/16bit_jxr_samples/sample.txt.jxr.npy",
        picturePathJxl = "$filesDirPath/16bit_jxl_samples/sample.txt.jxl",
        matrixPathJxl = "$filesDirPath/16bit_jxl_samples/sample.txt.jxl.npy",
        dtype = DataType.DoubleDataType,
        codeLPathPicture = "$filesDirPath/codeL_mask/sample.txt.codeLMask.npy.png"
    ),
    ImageData(
        matrixPath = "$filesDirPath/sample9.0.txt",
        picturePathPng = "$filesDirPath/sample9.0.png",
        matrixPathPng = "$filesDirPath/16bit_png_samples/sample9.0.png.npy",
        picturePathTiff = "$filesDirPath/sample9.0.txt.tiff",
        matrixPathTiff = "$filesDirPath/16bit_tiff_samples/sample9.0.tiff.npy",
        picturePathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.0.jp2",
        matrixPathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.0.jp2.npy",
        picturePathJxr = "$filesDirPath/16bit_jxr_samples/sample9.0.txt.jxr",
        matrixPathJxr = "$filesDirPath/16bit_jxr_samples/sample9.0.txt.jxr.npy",
        picturePathJxl = "$filesDirPath/16bit_jxl_samples/sample9.0.txt.jxl",
        matrixPathJxl = "$filesDirPath/16bit_jxl_samples/sample9.0.txt.jxl.npy",
        dtype = DataType.DoubleDataType,
        codeLPathPicture = "$filesDirPath/codeL_mask/sample9.0.txt.codeLMask.npy.png"
    ),
    ImageData(
        matrixPath = "$filesDirPath/sample9.2739.txt",
        picturePathPng = "$filesDirPath/sample9.2739.png",
        matrixPathPng = "$filesDirPath/16bit_png_samples/sample9.2739.png.npy",
        picturePathTiff = "$filesDirPath/sample9.2739.txt.tiff",
        matrixPathTiff = "$filesDirPath/16bit_tiff_samples/sample9.2739.tiff.npy",
        picturePathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.2739.jp2",
        matrixPathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.2739.jp2.npy",
        picturePathJxr = "$filesDirPath/16bit_jxr_samples/sample9.2739.txt.jxr",
        matrixPathJxr = "$filesDirPath/16bit_jxr_samples/sample9.2739.txt.jxr.npy",
        picturePathJxl = "$filesDirPath/16bit_jxl_samples/sample9.2739.txt.jxl",
        matrixPathJxl = "$filesDirPath/16bit_jxl_samples/sample9.2739.txt.jxl.npy",
        dtype = DataType.DoubleDataType,
        codeLPathPicture = "$filesDirPath/codeL_mask/sample9.2739.txt.codeLMask.npy.png"
    ),
    ImageData(
        matrixPath = "$filesDirPath/sample9.3758.txt",
        picturePathPng = "$filesDirPath/sample9.3758.png",
        matrixPathPng = "$filesDirPath/16bit_png_samples/sample9.3758.png.npy",
        picturePathTiff = "$filesDirPath/sample9.3758.txt.tiff",
        matrixPathTiff = "$filesDirPath/16bit_tiff_samples/sample9.3758.tiff.npy",
        picturePathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.3758.jp2",
        matrixPathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.3758.jp2.npy",
        picturePathJxr = "$filesDirPath/16bit_jxr_samples/sample9.3758.txt.jxr",
        matrixPathJxr = "$filesDirPath/16bit_jxr_samples/sample9.3758.txt.jxr.npy",
        picturePathJxl = "$filesDirPath/16bit_jxl_samples/sample9.3758.txt.jxl",
        matrixPathJxl = "$filesDirPath/16bit_jxl_samples/sample9.3758.txt.jxl.npy",
        dtype = DataType.DoubleDataType,
        codeLPathPicture = "$filesDirPath/codeL_mask/sample9.3758.txt.codeLMask.npy.png"
    ),
    ImageData(
        matrixPath = "$filesDirPath/sample9.5073.txt",
        picturePathPng = "$filesDirPath/sample9.5073.png",
        matrixPathPng = "$filesDirPath/16bit_tiff_samples/sample9.5073.tiff.npy",
        picturePathTiff = "$filesDirPath/sample9.5073.txt.tiff",
        matrixPathTiff = "$filesDirPath/16bit_tiff_samples/sample9.5073.tiff.npy",
        picturePathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.5073.jp2",
        matrixPathJp2PIL = "$filesDirPath/16bit_jp2_samples/PIL_sample9.5073.jp2.npy",
        picturePathJxr = "$filesDirPath/16bit_jxr_samples/sample9.5073.txt.jxr",
        matrixPathJxr = "$filesDirPath/16bit_jxr_samples/sample9.5073.txt.jxr.npy",
        picturePathJxl = "$filesDirPath/16bit_jxl_samples/sample9.5073.txt.jxl",
        matrixPathJxl = "$filesDirPath/16bit_jxl_samples/sample9.5073.txt.jxl.npy",
        dtype = DataType.DoubleDataType,
        codeLPathPicture = "$filesDirPath/codeL_mask/sample9.5073.txt.codeLMask.npy.png"
    ),
)

import string

import cv2
import numpy as np
from PIL import Image
from numpy import ndarray
from turbojpeg import TurboJPEG, TJPF_GRAY, TJSAMP_GRAY, TJFLAG_PROGRESSIVE, TJFLAG_FASTUPSAMPLE, TJFLAG_FASTDCT
import os
import imagecodecs


def write_16bit_picture_matrix_to_npy_file(image_name, output_file_name):
    im = Image.fromarray(np.array(Image.open(image_name)).astype("uint16"))
    print(im)
    print(im.mode)
    matrix = np.asarray(im)
    print(matrix.shape)
    print(matrix)
    print("Max value: ", np.max(matrix))
    print("Min value: ", np.min(matrix))
    np.save(output_file_name, matrix)


# `matrix` param can be `str` txt file path, or `ndarray` matrix
def write_16_bit_matrix_to_png(matrix, outputPngPath):
    if isinstance(matrix, str):
        data = np.loadtxt(matrix).astype(np.int16)
        bytesArr = data.tobytes()
        uint16Arr = np.frombuffer(bytesArr, dtype='uint16')
        data = uint16Arr

        arr = np.array(data)
        alt = arr.reshape(128, 128)
        alt = alt.clip(0, np.iinfo(np.uint16).max).round().astype(np.uint16)
    else:
        alt = matrix

    cv2.imwrite(outputPngPath, alt)


def convert_number_16bit_to_1_8bit(input):
    result = (input >> 8) & 0xff
    print(f"convert_number_16bit_to_1_8bit Input: {input} Result: {result}")
    return result


def convert_number_16bit_to_2_8bit(input):
    result = input & 0xff
    print(f"convert_number_16bit_to_2_8bit Input: {input} Result: {result}")
    return result


def read_16_bit_matrix_from_file(path):
    data = np.loadtxt(path).astype(np.int16)
    bytesArr = data.tobytes()
    uint16Arr = np.frombuffer(bytesArr, dtype='uint16')
    data = uint16Arr

    arr = np.array(data)
    alt = arr.reshape(128, 128)
    alt = alt.clip(0, np.iinfo(np.uint16).max).round().astype(np.uint16)
    return alt


def write_matrix_to_jpeg(quality, matrix, outputJpegPath):
    jpeg = TurboJPEG()
    out_file = open(outputJpegPath, 'wb')
    out_file.write(jpeg.encode(matrix, jpeg_subsample=TJSAMP_GRAY, quality=quality, pixel_format=TJPF_GRAY))
    out_file.close()


# JPEG 2000
def write_matrix_to_jp2(quality, matrix, outputJp2Path):
    Image.fromarray(matrix, 'I;16').save(outputJp2Path, "JPEG2000", quality_mode="dB", quality_layers=[quality])


# JPEG XR
def write_matrix_to_jxr(matrix, outputJxrPath, quality: float = None):
    jpegxr_data = imagecodecs.jpegxr_encode(matrix, hasalpha=False, photometric=imagecodecs.JPEGXR.PI.W0, level=quality)
    with open(outputJxrPath, "wb") as f:
        f.write(jpegxr_data)


# JPEG XL
# FIXME quality works incorrectly. As `distance` param has not clear diapason (NOT 0..100)
def write_matrix_to_jxl(matrix, outputJxrPath, quality: float = None):
    jpegxr_data = imagecodecs.jpegxl_encode(matrix, bitspersample=16, lossless=quality is None,
                                            photometric=imagecodecs.JPEGXL.COLOR_SPACE.GRAY, effort=7, distance=quality)
    with open(outputJxrPath, "wb") as f:
        f.write(jpegxr_data)


# cjxl --quality 20 sample.png 20_sample.jxl
def write_matrix_to_jxl_cjxl(matrix, outputJxrPath, quality: float = None):
    tmp_png_for_jxl = "tmp_for_jxl.png"
    write_16_bit_matrix_to_png(matrix, tmp_png_for_jxl)
    if quality is None:
        os.system(f"cjxl {tmp_png_for_jxl} {outputJxrPath}")
    else:
        os.system(f"cjxl --quality {quality} {tmp_png_for_jxl} {outputJxrPath}")
    os.remove(tmp_png_for_jxl)


def write_16bit_jxr_picture_matrix_to_npy_file(image_name, output_file_name):
    print(f"write_16bit_jxr_picture_matrix_to_npy_file: {os.path.basename(output_file_name)}")

    with open(image_name, "rb") as f:
        jpegxr_data = f.read()

    print(imagecodecs.jpegxr_check(jpegxr_data))

    image = imagecodecs.jpegxr_decode(jpegxr_data)
    print("Max value: ", np.max(image))
    print("Min value: ", np.min(image))
    np.save(output_file_name, image)


def write_16bit_jxl_picture_matrix_to_npy_file(image_name, output_file_name):
    print(f"write_16bit_jxl_picture_matrix_to_npy_file: {os.path.basename(output_file_name)}")

    with open(image_name, "rb") as f:
        jpegxl_data = f.read()

    image = imagecodecs.jpegxl_decode(jpegxl_data)
    print("Max value: ", np.max(image))
    print("Min value: ", np.min(image))
    np.save(output_file_name, image)


def read_matrix_from_jpeg(jpegPath):
    in_file = open(jpegPath, 'rb')
    jpeg = TurboJPEG()
    array = jpeg.decode(in_file.read(), pixel_format=TJPF_GRAY)
    return array


def create_int_from_bytes(b1, b2):
    ib1 = int(b1)
    ib2 = int(b2)
    combined_bytes = b''.join([ib1.to_bytes(1, "big"), ib2.to_bytes(1, "big")])
    return int.from_bytes(combined_bytes, byteorder='big')


# arr1 and arr2 shapes should equal
def combine_arrays(arr1, arr2, combiner):
    assert np.array_equal(np.shape(arr1), np.shape(arr2))

    result = np.zeros(shape=np.shape(arr1))
    result = np.zeros([128, 128])

    for i, j, o in np.ndindex(arr1.shape):
        result[i, j] = combiner(arr1[i, j, 0], arr2[i, j, 0])

    return result


def create_16bit_jp2_from_matrices():
    sample_matrix = read_16_bit_matrix_from_file(f"samples/sample.txt")
    sample9_0_matrix = read_16_bit_matrix_from_file(f"samples/sample9.0.txt")
    sample9_2739_matrix = read_16_bit_matrix_from_file(f"samples/sample9.2739.txt")
    sample9_3758_matrix = read_16_bit_matrix_from_file(f"samples/sample9.3758.txt")
    sample9_5073_matrix = read_16_bit_matrix_from_file(f"samples/sample9.5073.txt")

    write_matrix_to_jp2(100, sample_matrix, "16bit_jp2_samples/CV_sample.jp2")
    write_matrix_to_jp2(100, sample9_0_matrix, "16bit_jp2_samples/CV_sample9.0.jp2")
    write_matrix_to_jp2(100, sample9_2739_matrix, "16bit_jp2_samples/CV_sample9.2739.jp2")
    write_matrix_to_jp2(100, sample9_3758_matrix, "16bit_jp2_samples/CV_sample9.3758.jp2")
    write_matrix_to_jp2(100, sample9_5073_matrix, "16bit_jp2_samples/CV_sample9.5073.jp2")

    Image.fromarray(sample_matrix, 'I;16').save('16bit_jp2_samples/PIL_sample.jp2')
    Image.fromarray(sample9_0_matrix, 'I;16').save('16bit_jp2_samples/PIL_sample9.0.jp2')
    Image.fromarray(sample9_2739_matrix, 'I;16').save('16bit_jp2_samples/PIL_sample9.2739.jp2')
    Image.fromarray(sample9_3758_matrix, 'I;16').save('16bit_jp2_samples/PIL_sample9.3758.jp2')
    Image.fromarray(sample9_5073_matrix, 'I;16').save('16bit_jp2_samples/PIL_sample9.5073.jp2')

    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/CV_sample.jp2", "16bit_jp2_samples/CV_sample.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/CV_sample9.0.jp2",
                                           "16bit_jp2_samples/CV_sample9.0.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/CV_sample9.2739.jp2",
                                           "16bit_jp2_samples/CV_sample9.2739.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/CV_sample9.3758.jp2",
                                           "16bit_jp2_samples/CV_sample9.3758.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/CV_sample9.5073.jp2",
                                           "16bit_jp2_samples/CV_sample9.5073.jp2.npy")

    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/PIL_sample.jp2", "16bit_jp2_samples/PIL_sample.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/PIL_sample9.0.jp2",
                                           "16bit_jp2_samples/PIL_sample9.0.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/PIL_sample9.2739.jp2",
                                           "16bit_jp2_samples/PIL_sample9.2739.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/PIL_sample9.3758.jp2",
                                           "16bit_jp2_samples/PIL_sample9.3758.jp2.npy")
    write_16bit_picture_matrix_to_npy_file("16bit_jp2_samples/PIL_sample9.5073.jp2",
                                           "16bit_jp2_samples/PIL_sample9.5073.jp2.npy")


def create_16bit_jxr_diff_quality_from_matrices():
    matrices_path = [
        "samples/sample.txt",
        "samples/sample9.0.txt",
        "samples/sample9.2739.txt",
        "samples/sample9.3758.txt",
        "samples/sample9.5073.txt",
    ]

    for quality in range(0, 101, 10):
        for matrix_path in matrices_path:
            matrix = read_16_bit_matrix_from_file(matrix_path)
            pic_path = f"16bit_jxr_quality_test/{quality}_{os.path.basename(matrix_path)}.jxr"
            write_matrix_to_jxr(matrix, pic_path, quality)
            write_16bit_jxr_picture_matrix_to_npy_file(pic_path,
                                                       f"16bit_jxr_quality_test/{os.path.basename(pic_path)}.npy")


def create_16bit_jxl_diff_quality_from_matrices():
    matrices_path = [
        "samples/sample.txt",
        "samples/sample9.0.txt",
        "samples/sample9.2739.txt",
        "samples/sample9.3758.txt",
        "samples/sample9.5073.txt",
    ]

    for quality in range(0, 101, 10):
        for matrix_path in matrices_path:
            matrix = read_16_bit_matrix_from_file(matrix_path)
            pic_path = f"16bit_jxl_quality_test/{quality}_{os.path.basename(matrix_path)}.jxl"
            write_matrix_to_jxl_cjxl(matrix, pic_path, quality)
            write_16bit_jxl_picture_matrix_to_npy_file(pic_path,
                                                       f"16bit_jxl_quality_test/{os.path.basename(pic_path)}.npy")


def create_16bit_jp2_diff_quality_from_matrices():
    matrices_path = [
        "samples/sample.txt",
        "samples/sample9.0.txt",
        "samples/sample9.2739.txt",
        "samples/sample9.3758.txt",
        "samples/sample9.5073.txt",
    ]

    for quality in range(0, 101, 10):
        for matrix_path in matrices_path:
            matrix = read_16_bit_matrix_from_file(matrix_path)
            pic_path = f"16bit_jp2_quality_test/{quality}_{os.path.basename(matrix_path)}.jp2"
            write_matrix_to_jp2(quality, matrix, pic_path)
            write_16bit_picture_matrix_to_npy_file(pic_path, f"16bit_jp2_quality_test/{os.path.basename(pic_path)}.npy")


def create_16bit_jxr_from_matrices():
    matrices_path = [
        "samples/sample.txt",
        "samples/sample9.0.txt",
        "samples/sample9.2739.txt",
        "samples/sample9.3758.txt",
        "samples/sample9.5073.txt",
    ]

    for matrix_path in matrices_path:
        matrix = read_16_bit_matrix_from_file(matrix_path)

        print(os.path.basename(matrix_path))
        print("Max value: ", np.max(matrix))
        print("Min value: ", np.min(matrix))

        pic_path = f"16bit_jxr_samples/{os.path.basename(matrix_path)}.jxr"
        write_matrix_to_jxr(matrix, pic_path)
        write_16bit_jxr_picture_matrix_to_npy_file(pic_path, f"16bit_jxr_samples/{os.path.basename(pic_path)}.npy")
        print()


def create_16bit_jxl_from_matrices():
    matrices_path = [
        "samples/sample.txt",
        "samples/sample9.0.txt",
        "samples/sample9.2739.txt",
        "samples/sample9.3758.txt",
        "samples/sample9.5073.txt",
    ]

    for matrix_path in matrices_path:
        matrix = read_16_bit_matrix_from_file(matrix_path)

        print(os.path.basename(matrix_path))
        print("Max value: ", np.max(matrix))
        print("Min value: ", np.min(matrix))

        pic_path = f"16bit_jxl_samples/{os.path.basename(matrix_path)}.jxl"
        write_matrix_to_jxl(matrix, pic_path)
        write_16bit_jxl_picture_matrix_to_npy_file(pic_path, f"16bit_jxl_samples/{os.path.basename(pic_path)}.npy")
        print()


# https://github.com/linville/gray16lib/tree/main
if __name__ == '__main__':
    create_16bit_jxl_diff_quality_from_matrices()
    # create_16bit_jp2_diff_quality_from_matrices()
    # create_16bit_jxr_from_matrices()
    # create_16bit_jxr_diff_quality_from_matrices()
    # create_16bit_jxl_from_matrices()

    # file_name = "sample.txt"
    # matrix8bit1 = np.vectorize(convert_number_16bit_to_1_8bit)(matrix16bit)
    # matrix8bit2 = np.vectorize(convert_number_16bit_to_2_8bit)(matrix16bit)
    #
    # print(f"matrix16bit {matrix16bit.max()} {matrix16bit.min()}")
    # print(f"matrix8bit1 {matrix8bit1.max()} {matrix8bit1.min()}")
    # print(f"matrix8bit2 {matrix8bit2.max()} {matrix8bit2.min()}")
    #
    # image = Image.fromarray(matrix16bit, 'I;16')
    # image.save('16bit_jxl_samples/PIL_sample16bit.jxl')
    # write_matrix_to_jp2(100, matrix16bit,
    #                             "16bit_jp2_samples/sample16bit.jp2")
    # write_matrix_to_jp2(100, matrix8bit1,
    #                      "16bit_jp2_samples/sample8bit1.jp2")
    # write_matrix_to_jp2(100, matrix8bit2,
    #                      "16bit_jp2_samples/sample8bit2.jp2")

    # jpeg_matrix_8bi1 = read_matrix_from_jpeg("jpeg_samples/sample8bit1.jpg")
    # jpeg_matrix_8bi2 = read_matrix_from_jpeg("jpeg_samples/sample8bit2.jpg")
    #
    # print(matrix16bit[0][0]) # 25346
    # print(jpeg_matrix_8bi1[0][0]) # 99 ->
    # print(jpeg_matrix_8bi2[0][0]) # 2 ->
    #
    # # combined_arr = combine_arrays(matrix8bit1, matrix8bit2, create_int_from_bytes)
    # combined_arr = combine_arrays(jpeg_matrix_8bi1, jpeg_matrix_8bi2, create_int_from_bytes)
    # print(f"combined_arr {combined_arr.max()} {combined_arr.min()}")
    # # print(f"combined_arr shape: {np.shape(combined_arr)}")
    # print(combined_arr[0][0])

    # cv2.imwrite(f"jpeg_samples/from_jpeg_b1_b2.png", combined_arr)

# cv2.imwrite(f"16bit_tiff_samples/{file_name}.tiff", matrix16bit)
# cv2.imwrite("16bit_tiff_samples/sample8bit1.tiff", matrix8bit1)
# cv2.imwrite("16bit_tiff_samples/sample8bit2.tiff", matrix8bit2)

# write_matrix_to_jpeg(100, matrix16bit,
#                             "16bit_jp2_samples/sample16bit.jp2")
# write_matrix_to_jpeg(100, matrix8bit1,
#                      "16bit_jp2_samples/sample8bit1.jp2")
# write_matrix_to_jpeg(100, matrix8bit2,
#                      "16bit_jp2_samples/sample8bit2.jp2")
#
#                            "16bit_samples/sample9.0.png")
#
#                            "16bit_samples/sample9.2739.png")
#
#                            "16bit_samples/sample9.3758.png")

#                            "16bit_samples/sample9.5073.png")

# write_16bit_picture_matrix_to_file("output_biharmonic_inpainting.png", "8-bit-256-x-256-Grayscale-Lena-Image.png.txt")
# write_16bit_picture_matrix_to_file("output_biharmonic_inpainting.png", "output_biharmonic_inpainting.txt")

# data = np.loadtxt("sample.txt").astype(np.int16)
# bytesArr = data.tobytes()
# uint16Arr = np.frombuffer(bytesArr, dtype='uint16')
# data = uint16Arr
#
# # print("mode: ", data.mode)
# print("Min value: ", np.min(data))
# print("Max value: ", np.max(data))
# arr = np.array(data)
# # #
# alt = arr.reshape(128, 128)
# print(np.shape(alt))
# alt = alt.clip(0, np.iinfo(np.uint16).max).round().astype(np.uint16)
# cv2.imwrite('bytes_transfer_output.png', alt)

# write_16bit_picture_matrix_to_npy_file("bytes_transfer_output.png", "output_biharmonic_inpainting.npy")
# write_16bit_picture_matrix_to_npy_file("unnamed (11).png", "output_biharmonic_inpainting.npy")

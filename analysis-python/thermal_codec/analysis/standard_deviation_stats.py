from PIL import Image
import numpy as np
import os
import math
import imagecodecs


def get_pic_matrix(image_path):
    return np.array(Image.open(image_path))


def print_rgb_stddev(picA_path, picB_path):
    picA_matrix = get_pic_matrix(picA_path)
    picB_matrix = get_pic_matrix(picB_path)

    if (picA_matrix.shape != picB_matrix.shape):
        print("ERROR: pics have different shapes")
        exit(1)

    picA_r, picA_g, picA_b = picA_matrix.transpose()
    picB_r, picB_g, picB_b = picB_matrix.transpose()

    picR_StdDev = math.sqrt(((picA_r - picB_r) ** 2).mean())
    picG_StdDev = math.sqrt(((picA_g - picB_g) ** 2).mean())
    picB_StdDev = math.sqrt(((picA_b - picB_b) ** 2).mean())

    print(f"Avg StdDev {(picR_StdDev + picG_StdDev + picB_StdDev) / 3}")
    print(f"R StdDev {picR_StdDev}")
    print(f"G StdDev {picG_StdDev}")
    print(f"B StdDev {picB_StdDev}")

def print_rgb_stddev_matrix(picA_matrix, picB_matrix):
    if (picA_matrix.shape != picB_matrix.shape):
        print("ERROR: pics have different shapes")
        exit(1)

    picA_r, picA_g, picA_b = picA_matrix.transpose()
    picB_r, picB_g, picB_b = picB_matrix.transpose()

    picR_StdDev = math.sqrt(((picA_r - picB_r) ** 2).mean())
    picG_StdDev = math.sqrt(((picA_g - picB_g) ** 2).mean())
    picB_StdDev = math.sqrt(((picA_b - picB_b) ** 2).mean())

    print(f"Avg StdDev {(picR_StdDev + picG_StdDev + picB_StdDev) / 3}")
    print(f"R StdDev {picR_StdDev}")
    print(f"G StdDev {picG_StdDev}")
    print(f"B StdDev {picB_StdDev}")


if __name__ == '__main__':
    picBmp = "template128.bmp"
    picBmpSize = os.stat(picBmp).st_size

    # ============= JPEG
    # for quality in range(100, 100 + 1, 1):
    #     compressedPic = f"cjpeg_qualities/cjpeg_qualities_{quality}.jpg"
    #
    #     print(f"Quality {quality}")
    #     print(f"CR: {picBmpSize / os.stat(compressedPic).st_size}")
    #     print_rgb_stddev(picBmp, compressedPic)
    #     print()



    # ============ JXL
    for quality in range(1, 100 + 1, 1):
        compressedPic = f"cjxl_qualities/cjxl_qualities_{quality}.jxl"

        print(f"Distance {quality}")
        print(f"CR: {picBmpSize / os.stat(compressedPic).st_size}")

        with open(compressedPic, "rb") as f:
            compressedPic = imagecodecs.jpegxl_decode(bytearray(f.read()))
            print_rgb_stddev_matrix(get_pic_matrix(picBmp), compressedPic)
        print()

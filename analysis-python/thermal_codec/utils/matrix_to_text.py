import sys
import os

import numpy as np
from PIL import Image


def write_16bit_picture_matrix_to_file(image_name, output_file_name):
    im = Image.fromarray(np.array(Image.open(image_name)).astype("uint16"))
    print(im)
    print(im.mode)
    matrix = np.asarray(im)
    print(matrix.shape)
    print(matrix)
    print("Max value: ", np.max(matrix))
    print("Min value: ", np.min(matrix))
    np.savetxt(output_file_name, matrix, fmt='%.1f')


def write_8bit_picture_matrix_to_file(image_name, output_file_name):
    im = Image.fromarray(np.array(Image.open(image_name)).astype("uint8"))
    print(im)
    print(im.mode)
    matrix = np.asarray(im)
    print(matrix.shape)
    print(matrix)
    print("Max value: ", np.max(matrix))
    print("Min value: ", np.min(matrix))
    np.savetxt(output_file_name, matrix, fmt='%.1f')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m thermal_codec.utils.matrix_to_text IMAGE_DIR")
    images_folder = sys.argv[1]

    file_list = os.listdir(images_folder)
    print("Files in folder: ", len(file_list))

    for file in file_list:
        if file.endswith('.tiff'):
            file_path = os.path.join(images_folder, file)
            write_16bit_picture_matrix_to_file(
                file_path,
                file_path + ".txt",
            )

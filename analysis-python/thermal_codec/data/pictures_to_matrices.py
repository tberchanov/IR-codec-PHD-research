import sys
from PIL import Image
from pathlib import Path
import numpy as np


def write_picture_matrix_to_npy_file16(image_name, output_file_name):
    im = Image.fromarray(np.array(Image.open(image_name)).astype("uint16"))
    print(image_name)
    matrix = np.asarray(im)
    print(f"Max: {np.max(matrix)} Min: {np.min(matrix)}")
    print(f"Shape: {matrix.shape}")
    print()
    np.save(output_file_name, matrix)


def write_picture_matrix_to_npy_file(image_name, output_file_name):
    im = Image.fromarray(np.array(Image.open(image_name)))
    print(image_name)
    matrix = np.asarray(im)
    print(f"Max: {np.max(matrix)} Min: {np.min(matrix)}")
    print(f"Shape: {matrix.shape}")
    print()
    np.save(output_file_name, matrix)


# Convert folder of pictures to matrices
if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m thermal_codec.data.pictures_to_matrices IMAGE_DIR [OUTPUT_DIR]"
        )
    inputDir = Path(sys.argv[1])
    outputDir = Path(sys.argv[2]) if len(sys.argv) > 2 else inputDir

    for imagePath in inputDir.iterdir():
        if not imagePath.__str__().endswith(".png"):
            continue
        write_picture_matrix_to_npy_file(imagePath, Path(outputDir, imagePath.name.__str__() + ".npy"))

"""Sweep JPEG XL distance settings using the imagecodecs JPEG XL encoder.

    python -m thermal_codec.codec.run_cjxl [INPUT_IMAGE] [OUTPUT_DIR]
"""

import os
import sys

import imagecodecs
import numpy as np
from PIL import Image

DEFAULT_INPUT = "template128.bmp"
DEFAULT_OUTPUT_DIR = "cjxl_qualities"


def compress(input_pic_path, outputs_dir, from_quality=100, to_quality=100, step=1, ):
    input_pic = np.array(Image.open(input_pic_path))

    for quality in range(from_quality, to_quality+1, step):
        outfile_path = f"{outputs_dir}/{outputs_dir}_{quality}.jxl"
        jpegxl_data = imagecodecs.jpegxl_encode(input_pic, lossless=quality is None, distance=quality)
        with open(outfile_path, "wb") as f:
            f.write(jpegxl_data)


if __name__ == '__main__':
    # After 25 distance no changes
    source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    target = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_DIR
    os.makedirs(target, exist_ok=True)
    compress(source, target, from_quality=1, to_quality=100)
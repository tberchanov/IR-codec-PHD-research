import sys
import imageio.v3 as iio
import numpy as np


def convert_16bit_tif_to_16bit_png(input_path: str, output_path: str):
    """
    Reads a 16-bit TIFF image and writes it out as a 16-bit PNG, preserving full bit depth.
    """
    # Read image into a NumPy array
    # imageio automatically preserves bit depth if the TIFF is indeed 16 bits.
    img_array = iio.imread(input_path)

    # Check if the image is 16-bit
    if img_array.dtype != np.uint16:
        print(f"Warning: The image may not be 16-bit. Detected dtype = {img_array.dtype}")

    # Save the image as a PNG while preserving bit depth
    iio.imwrite(output_path, img_array, extension=".png")

    print(f"Conversion complete.\nInput: {input_path}\nOutput: {output_path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m thermal_codec.data.convert_tiff_to_png INPUT.tiff [OUTPUT.png]"
        )
    source = sys.argv[1]
    target = sys.argv[2] if len(sys.argv) > 2 else source + ".png"
    convert_16bit_tif_to_16bit_png(source, target)

"""Show a decoded image side by side with its original.

Usage:
    python -m thermal_codec.visualization.show_image DECODED ORIGINAL
"""

import argparse

import matplotlib.pyplot as plt
from PIL import Image

DEFAULT_DECODED = "16bit_tiff_samples/sample.png"
DEFAULT_ORIGINAL = "16bit_tiff_samples/sample9.2739.png"


def show_side_by_side(decoded_path: str, original_path: str) -> None:
    """Display two grayscale images next to each other for visual comparison."""
    img_dec = Image.open(decoded_path)
    img_orig = Image.open(original_path)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(img_dec, cmap='gray')
    axs[0].set_title("Decoded Image")
    axs[1].imshow(img_orig, cmap='gray')
    axs[1].set_title("Original Image")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded", nargs="?", default=DEFAULT_DECODED)
    parser.add_argument("original", nargs="?", default=DEFAULT_ORIGINAL)
    args = parser.parse_args()
    show_side_by_side(args.decoded, args.original)

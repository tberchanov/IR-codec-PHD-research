"""Display each 16-bit IR frame in a directory next to its intensity histogram.

Usage:
    python -m thermal_codec.data.histograms_16bit_ir [IMAGE_DIR]
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DEFAULT_IMAGE_DIR = '16bit_tiff_samples'


def show_histograms(folder_path: str = DEFAULT_IMAGE_DIR) -> None:
    """Plot every .tiff/.bmp frame in `folder_path` beside its histogram."""
    for filename in sorted(os.listdir(folder_path)):
        if not (filename.endswith('.tiff') or filename.endswith('.bmp')):
            continue

        img = Image.open(os.path.join(folder_path, filename))
        img_array = np.array(img)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title(filename)

        if img_array.dtype == np.uint8:
            axes[1].hist(img_array.ravel(), bins=256, range=(0, 255), fc='k', ec='k')
        elif img_array.dtype == np.uint16:
            axes[1].hist(img_array.ravel(), bins=256, range=(0, 65535), fc='k', ec='k')
        axes[1].set_title('Histogram')

        plt.show()


def histogram_equalization_cv2(img_array_for_equal):
    return cv2.equalizeHist(img_array_for_equal)


def histogram_equalization(img_array_for_equal):
    if img_array_for_equal.dtype == np.uint8:
        hist, bins = np.histogram(img_array_for_equal.flatten(), 256, [0, 256])
    elif img_array_for_equal.dtype == np.uint16:
        hist, bins = np.histogram(img_array_for_equal.flatten(), 65536, [0, 65536])
    else:
        raise ValueError("Unsupported image data type")

    cdf = hist.cumsum()
    cdf_normalized = cdf * (hist.max() / cdf.max())

    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf = np.ma.filled(cdf_m, 0).astype('uint8')

    return cdf[img_array_for_equal]


if __name__ == '__main__':
    show_histograms(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE_DIR)

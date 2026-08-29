import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
from thermal_codec.paths import PYTHON_PROJECT_DIR


def calculate_ssim(img1: np.ndarray, img2: np.ndarray, data_range: float = 65535.0) -> float:
    """Calculate SSIM between two images. Expects float arrays (e.g. uint16 cast to float64)."""
    return structural_similarity(img1, img2, data_range=data_range)


def _load_image_as_float(path: str) -> np.ndarray:
    """Load image from PNG or NPY file. Returns float64 array with raw pixel values."""
    if path.lower().endswith(".npy"):
        arr = np.load(path).astype(np.float64)
    else:
        arr = np.array(Image.open(path)).astype("uint16").astype(np.float64)
    return arr


def calculate_and_print_ssim(original_path: str, restored_path: str) -> float:
    """
    Load two 16-bit grayscale images (PNG or NPY), compute SSIM, and print the result.

    PNG files are loaded via PIL. NPY files are loaded as raw pixel value arrays.

    Parameters
    ----------
    original_path : str
        Path to the original image (PNG or NPY)
    restored_path : str
        Path to the restored image (PNG or NPY)

    Returns
    -------
    float
        SSIM value between the two images
    """
    data_range = 65535.0
    original_float = _load_image_as_float(original_path)
    restored_float = _load_image_as_float(restored_path)
    ssim_value = calculate_ssim(original_float, restored_float, data_range)
    print(f"SSIM (original vs restored): {ssim_value:.6f}")
    return ssim_value


if __name__ == "__main__":
    original_path = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/030_01_D2_th.png")

    # restored_path = str(PYTHON_PROJECT_DIR / "codec/030_01_D2_th/restored.png")
    # restored_path = str(PYTHON_PROJECT_DIR / "general_codecs_ir_test/sample_matrix_hevc_decoded.npy")
    restored_path = str(PYTHON_PROJECT_DIR / "general_codecs_ir_test/sample_matrix_jp2_decoded.npy")
    calculate_and_print_ssim(original_path, restored_path)

import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
from thermal_codec.paths import PYTHON_PROJECT_DIR


def display_16bit_msb_lsb(image_path: str):
    """
    Load a 16-bit grayscale PNG image and display MSB and LSB 8-bit matrices.
    
    Args:
        image_path: Path to the 16-bit PNG grayscale image
    """
    # Load the 16-bit PNG image
    img = iio.imread(image_path)
    
    # Check if image is 16-bit
    if img.dtype != np.uint16:
        raise ValueError(f"Expected 16-bit image (uint16), but got {img.dtype}")
    
    # Check if image is grayscale (2D array)
    if img.ndim != 2:
        raise ValueError(f"Expected grayscale image (2D array), but got shape {img.shape}")
    
    # Extract MSB (most significant 8 bits): right shift by 8 bits
    msb_matrix = (img >> 8).astype(np.uint8)
    
    # Extract LSB (least significant 8 bits): mask with 0xff
    lsb_matrix = (img & 0xff).astype(np.uint8)
    
    # Create a figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Display MSB matrix
    axes[0].imshow(msb_matrix, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('MSB (Most Significant 8 bits)')
    axes[0].axis('off')
    
    # Display LSB matrix
    axes[1].imshow(lsb_matrix, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('LSB (Least Significant 8 bits)')
    axes[1].axis('off')
    
    # Adjust layout and show
    plt.tight_layout()
    plt.show()
    
    return msb_matrix, lsb_matrix


if __name__ == '__main__':
    # display_16bit_msb_lsb(str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_098.png"))
    display_16bit_msb_lsb(str(PYTHON_PROJECT_DIR / "16bit_converted/obj_022_01_D3_th.png"))


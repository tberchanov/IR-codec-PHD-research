import math

import numpy as np
import matplotlib.pyplot as plt
from skimage import data, restoration
from skimage.restoration import inpaint
from skimage.util import random_noise
from skimage.morphology import disk
from skimage.filters import rank

from thermal_codec.data.masks.drop_pixels_by_mask import get_original_and_damaged_images


def restore_dropped_pixels_by_mask(image, mask):
    """
    Restore pixels in an image where the mask has value 1.
    
    Parameters:
    -----------
    image : numpy.ndarray
        Input image matrix (2D grayscale or 3D color)
    mask : numpy.ndarray
        Binary mask matrix where 1 indicates pixels to be restored
        
    Returns:
    --------
    numpy.ndarray
        Image with restored pixels
    """
    # Store original data type and value range
    original_dtype = image.dtype
    original_min = image.min()
    original_max = image.max()
    
    # Normalize image to 0-1 range for inpainting
    image_normalized = (image.astype(np.float64) - original_min) / (original_max - original_min)
    
    # Ensure mask is boolean
    mask_bool = mask.astype(bool)
    
    # Use inpaint_biharmonic to restore the pixels
    restored_normalized = inpaint.inpaint_biharmonic(image_normalized, mask_bool)
    
    # Scale back to original range and data type
    restored_image = restored_normalized * (original_max - original_min) + original_min
    restored_image = restored_image.astype(original_dtype)
    
    return restored_image


def main():
    original_image, damaged_image, exclusions_mask = get_original_and_damaged_images()
    
    
    # Convert original_image and damaged_image from 16 bit to 8 bit
    # if original_image.dtype == np.uint16:
    #     original_image = ((original_image / 65535) * 255).astype(np.uint8)
    # if damaged_image.dtype == np.uint16:
    #     damaged_image = ((damaged_image / 65535) * 255).astype(np.uint8)


    # Debug information
    print(f"Original image - dtype: {original_image.dtype}, shape: {original_image.shape}, range: [{original_image.min():.2f}, {original_image.max():.2f}]")
    print(f"Damaged image - dtype: {damaged_image.dtype}, shape: {damaged_image.shape}, range: [{damaged_image.min():.2f}, {damaged_image.max():.2f}]")
    print(f"Mask - dtype: {exclusions_mask.dtype}, shape: {exclusions_mask.shape}, unique values: {np.unique(exclusions_mask)}")
    print(f"Mask sum (pixels to restore): {np.sum(exclusions_mask)}")
    
    print("Restoring dropped pixels...")
    restored_image = restore_dropped_pixels_by_mask(damaged_image, exclusions_mask)
    
    print(f"Restored image - dtype: {restored_image.dtype}, shape: {restored_image.shape}, range: [{restored_image.min():.2f}, {restored_image.max():.2f}]")

    # Calculate and display restoration quality metrics
    mse_damaged = math.sqrt(np.mean((original_image - damaged_image) ** 2))
    mse_restored = math.sqrt(np.mean((original_image - restored_image) ** 2))

    print(f"\nRestoration Quality Metrics:")
    print(f"MSE (Original vs Damaged): {mse_damaged:.2f}")
    print(f"MSE (Original vs Restored): {mse_restored:.2f}")
    print(f"Improvement factor: {mse_damaged / mse_restored:.2f}x")

    # Display results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(damaged_image, cmap='gray')
    axes[0, 1].set_title('Damaged Image (Dropped Pixels)')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(exclusions_mask, cmap='gray')
    axes[1, 0].set_title('Mask (White = Dropped Pixels)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(restored_image, cmap='gray')
    axes[1, 1].set_title('Restored Image')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Calculate pixel-to-pixel RMSD (squared difference at each pixel)
    # Convert to float64 to avoid overflow during calculation
    original_float = original_image.astype(np.float64)
    restored_float = restored_image.astype(np.float64)
    
    # Calculate squared difference at each pixel (component of RMSD)
    pixel_rmsd = np.sqrt((original_float - restored_float) ** 2)
    
    # Display RMSD heatmap in a separate window
    fig_heatmap, ax_heatmap = plt.subplots(figsize=(10, 8))
    im = ax_heatmap.imshow(pixel_rmsd, cmap='viridis', interpolation='nearest')
    ax_heatmap.set_title('Pixel-to-Pixel RMSD: Original vs Restored', fontsize=14, fontweight='bold')
    ax_heatmap.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_heatmap, fraction=0.046, pad=0.04)
    cbar.set_label('RMSD Value', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics about the RMSD heatmap
    print(f"\nRMSD Heatmap Statistics:")
    print(f"Min RMSD: {pixel_rmsd.min():.2f}")
    print(f"Max RMSD: {pixel_rmsd.max():.2f}")
    print(f"Mean RMSD: {pixel_rmsd.mean():.2f}")
    print(f"Median RMSD: {np.median(pixel_rmsd):.2f}")
    print(f"RMSD at restored pixels (mask=1): {pixel_rmsd[exclusions_mask.astype(bool)].mean():.2f}")
    print(f"RMSD at non-restored pixels (mask=0): {pixel_rmsd[~exclusions_mask.astype(bool)].mean():.2f}")
    
    return original_image, damaged_image, restored_image, exclusions_mask


if __name__ == "__main__":
    main()
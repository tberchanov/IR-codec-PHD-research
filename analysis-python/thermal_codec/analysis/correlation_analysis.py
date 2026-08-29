"""
correlation_analysis.py
=======================

Calculate and visualize spatial correlation heatmaps for images.

Provides:
- Pixel-wise correlation (horizontal and vertical)
- 8x8 block correlation
- Correlation heatmap visualizations

Usage:
------
    python correlation_analysis.py [image_path]
    
    If no image path is provided, uses a sample image from the project.
"""

from __future__ import annotations

import pathlib
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import pearsonr
from skimage import img_as_float
from thermal_codec.paths import PYTHON_PROJECT_DIR


def load_image(image_path: str) -> np.ndarray:
    """Load an image and convert to grayscale if needed."""
    img = Image.open(image_path)
    img_array = np.array(img)
    
    # Convert to grayscale if RGB
    if img_array.ndim == 3:
        if img_array.shape[2] == 3:
            img_array = np.dot(img_array[..., :3], [0.2989, 0.5870, 0.1140])
        elif img_array.shape[2] == 4:
            img_array = np.dot(img_array[..., :3], [0.2989, 0.5870, 0.1140])
    
    # Normalize to [0, 1]
    if img_array.dtype == np.uint16:
        img_array = img_array.astype(np.float32) / 65535.0
    elif img_array.dtype == np.uint8:
        img_array = img_array.astype(np.float32) / 255.0
    else:
        img_array = img_as_float(img_array)
    
    return img_array


def calculate_pixel_correlation(
    image: np.ndarray,
    shift: Tuple[int, int] = (0, 1)
) -> Tuple[np.ndarray, float]:
    """
    Calculate correlation by shifting the image and computing local correlation.
    
    Returns:
        Tuple of (correlation_map, global_correlation).
    """
    h, w = image.shape
    dy, dx = shift
    
    # Create shifted version
    shifted = np.roll(image, shift=shift, axis=(0, 1))
    
    # Mask out invalid regions (where roll wrapped around)
    if dy > 0:
        shifted[:dy, :] = np.nan
    elif dy < 0:
        shifted[dy:, :] = np.nan
    
    if dx > 0:
        shifted[:, :dx] = np.nan
    elif dx < 0:
        shifted[:, dx:] = np.nan
    
    # Global correlation
    valid_mask = ~np.isnan(shifted)
    original_flat = image[valid_mask]
    shifted_flat = shifted[valid_mask]
    
    if len(original_flat) > 1 and np.std(original_flat) > 1e-10:
        global_corr, _ = pearsonr(original_flat, shifted_flat)
        global_corr = global_corr if not np.isnan(global_corr) else 0.0
    else:
        global_corr = 0.0
    
    # Local correlation using sliding window
    window_size = 8
    half = window_size // 2
    padded_orig = np.pad(image, half, mode='edge')
    padded_shift = np.pad(shifted, half, mode='edge')
    padded_shift[np.isnan(padded_shift)] = 0
    
    correlation_map = np.zeros_like(image)
    
    for i in range(h):
        for j in range(w):
            orig_window = padded_orig[i:i+window_size, j:j+window_size].flatten()
            shift_window = padded_shift[i:i+window_size, j:j+window_size].flatten()
            
            if np.std(orig_window) > 1e-10 and np.std(shift_window) > 1e-10:
                corr, _ = pearsonr(orig_window, shift_window)
                correlation_map[i, j] = corr if not np.isnan(corr) else 0.0
    
    return correlation_map, global_corr


def calculate_block_correlation(
    image: np.ndarray,
    block_size: int = 8
) -> np.ndarray:
    """
    Calculate correlation between 8x8 blocks.
    
    Returns:
        Correlation map (upsampled to image size).
    """
    h, w = image.shape
    
    # Calculate number of blocks
    n_blocks_h = h // block_size
    n_blocks_w = w // block_size
    
    # Trim image to fit blocks exactly
    trimmed_h = n_blocks_h * block_size
    trimmed_w = n_blocks_w * block_size
    trimmed_image = image[:trimmed_h, :trimmed_w]
    
    # Reshape into blocks
    blocks = trimmed_image.reshape(
        n_blocks_h, block_size, n_blocks_w, block_size
    )
    blocks = blocks.transpose(0, 2, 1, 3)  # (n_blocks_h, n_blocks_w, block_size, block_size)
    
    # Calculate correlation between adjacent blocks
    # Horizontal correlation
    h_corr = np.zeros((n_blocks_h, n_blocks_w - 1))
    for i in range(n_blocks_h):
        for j in range(n_blocks_w - 1):
            block1 = blocks[i, j].flatten()
            block2 = blocks[i, j + 1].flatten()
            if np.std(block1) > 1e-10 and np.std(block2) > 1e-10:
                corr, _ = pearsonr(block1, block2)
                h_corr[i, j] = corr if not np.isnan(corr) else 0.0
    
    # Vertical correlation
    v_corr = np.zeros((n_blocks_h - 1, n_blocks_w))
    for i in range(n_blocks_h - 1):
        for j in range(n_blocks_w):
            block1 = blocks[i, j].flatten()
            block2 = blocks[i + 1, j].flatten()
            if np.std(block1) > 1e-10 and np.std(block2) > 1e-10:
                corr, _ = pearsonr(block1, block2)
                v_corr[i, j] = corr if not np.isnan(corr) else 0.0
    
    # Create full correlation map (upsampled to image size)
    correlation_map = np.zeros_like(image)
    
    # Fill horizontal correlations
    for i in range(n_blocks_h):
        for j in range(n_blocks_w - 1):
            start_col = j * block_size
            end_col = (j + 1) * block_size
            start_row = i * block_size
            end_row = (i + 1) * block_size
            correlation_map[start_row:end_row, start_col:end_col] = h_corr[i, j]
    
    # Fill vertical correlations (average with horizontal where they overlap)
    for i in range(n_blocks_h - 1):
        for j in range(n_blocks_w):
            start_col = j * block_size
            end_col = (j + 1) * block_size
            start_row = i * block_size
            end_row = (i + 1) * block_size
            existing = correlation_map[start_row:end_row, start_col:end_col]
            correlation_map[start_row:end_row, start_col:end_col] = (
                (existing + v_corr[i, j]) / 2
            )
    
    return correlation_map


def display_correlation_heatmap(
    image: np.ndarray,
    correlation_map: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """
    Display the original image, correlation heatmap, and overlay side by side.
    
    Parameters
    ----------
    image:
        Original 2D image array.
    correlation_map:
        Correlation map to display.
    save_path:
        Optional path to save the figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Correlation heatmap
    im1 = axes[1].imshow(correlation_map, cmap='plasma', vmin=-1, vmax=1, interpolation='nearest')
    axes[1].set_title('Correlation Heatmap')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label='Correlation')
    
    # Overlay correlation on original image
    axes[2].imshow(image, cmap='gray', alpha=0.6)
    im2 = axes[2].imshow(correlation_map, cmap='plasma', alpha=0.7, vmin=-1, vmax=1, interpolation='nearest')
    axes[2].set_title('Correlation Overlay')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label='Correlation')
    
    fig.suptitle('Image Correlation Analysis', fontsize=16, fontweight='bold')
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def analyze_correlation(
    image: np.ndarray,
    use_block_correlation: bool = False,
    block_size: int = 8,
) -> np.ndarray:
    """
    Main function to calculate correlation heatmap from image.
    
    Parameters
    ----------
    image:
        2D numpy array representing the image.
    use_block_correlation:
        If True, use block correlation. If False, use pixel-wise correlation.
    block_size:
        Block size for block correlation (e.g. 4 for 4x4, 8 for 8x8).
        
    Returns
    -------
    Correlation map as 2D numpy array.
    """
    if image.ndim != 2:
        raise ValueError(f"Image must be 2D, got shape {image.shape}")
    
    if use_block_correlation:
        print(f"Calculating {block_size}x{block_size} block correlations...")
        correlation_map = calculate_block_correlation(image, block_size=block_size)
    else:
        print("Calculating pixel-wise correlations...")
        h_corr_map, h_global = calculate_pixel_correlation(image, shift=(0, 1))
        print(f"  Horizontal global correlation: {h_global:.4f}")
        
        v_corr_map, v_global = calculate_pixel_correlation(image, shift=(1, 0))
        print(f"  Vertical global correlation: {v_global:.4f}")
        
        correlation_map = (h_corr_map + v_corr_map) / 2
    
    print(f"Correlation statistics:")
    print(f"  Min: {np.min(correlation_map):.4f}")
    print(f"  Max: {np.max(correlation_map):.4f}")
    print(f"  Mean: {np.mean(correlation_map):.4f}")
    print(f"  Std: {np.std(correlation_map):.4f}")
    
    return correlation_map


def main() -> None:
    """Main entry point."""
    # Hardcoded experiment arguments
    image_path = str(PYTHON_PROJECT_DIR / "16bit_png_samples/sample9.3758.png")
    block_size = 4
    use_block_correlation = True
    save_path = None

    if not pathlib.Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return

    # Load image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    print(f"Image shape: {image.shape}, dtype: {image.dtype}")

    # Calculate correlation (4x4 block correlation)
    correlation_map = analyze_correlation(
        image,
        use_block_correlation=use_block_correlation,
        block_size=block_size,
    )

    # Display results
    display_correlation_heatmap(image, correlation_map, save_path=save_path)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()

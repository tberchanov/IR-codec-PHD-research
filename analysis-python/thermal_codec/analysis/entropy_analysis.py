"""
entropy_analysis.py
===================

This script performs entropy analysis on images to measure local information content.
It calculates local entropy for each pixel using a sliding window and visualizes
the results as a heatmap.

Entropy measures the amount of information or randomness in a local region:
- High entropy: High variability, more information (edges, textures)
- Low entropy: Low variability, less information (uniform regions)

Usage:
------
    python entropy_analysis.py [image_path]
    
    If no image path is provided, uses a sample image from the project.
"""

from __future__ import annotations

import pathlib
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import img_as_float
from thermal_codec.paths import PYTHON_PROJECT_DIR


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image and convert to grayscale if needed.
    
    Parameters
    ----------
    image_path:
        Path to the image file.
        
    Returns
    -------
    Grayscale image as 2D numpy array (float in [0, 1]).
    """
    img = Image.open(image_path)
    img_array = np.array(img)
    
    # Convert to grayscale if RGB
    if img_array.ndim == 3:
        # Use luminance formula
        if img_array.shape[2] == 3:
            img_array = np.dot(img_array[..., :3], [0.2989, 0.5870, 0.1140])
        elif img_array.shape[2] == 4:
            # RGBA - use only RGB channels
            img_array = np.dot(img_array[..., :3], [0.2989, 0.5870, 0.1140])
    
    # Normalize to [0, 1]
    if img_array.dtype == np.uint16:
        img_array = img_array.astype(np.float32) / 65535.0
    elif img_array.dtype == np.uint8:
        img_array = img_array.astype(np.float32) / 255.0
    else:
        img_array = img_as_float(img_array)
    
    return img_array


def calculate_local_entropy(
    image: np.ndarray,
    window_size: int = 8,
    bins: int = 256
) -> np.ndarray:
    """
    Calculate local entropy for each pixel using a sliding window.
    
    Entropy is calculated as: H = -Σ(p(x) * log2(p(x)))
    where p(x) is the probability of value x in the local window.
    
    Parameters
    ----------
    image:
        2D grayscale image (values in [0, 1]).
    window_size:
        Size of the sliding window (e.g. 4 for 4x4). Default is 8.
    bins:
        Number of bins for histogram calculation. Default is 256.
        
    Returns
    -------
    Entropy map with same shape as input image.
    """
    # Quantize image to bins for histogram calculation
    # Scale to [0, bins-1] range
    quantized = (image * (bins - 1)).astype(np.int32)
    
    # Pad image to handle borders
    half = window_size // 2
    padded = np.pad(quantized, half, mode='edge')
    
    h, w = image.shape
    entropy_map = np.zeros_like(image)
    
    # Calculate entropy for each pixel
    for i in range(h):
        for j in range(w):
            # Extract local window
            window = padded[i:i+window_size, j:j+window_size].flatten()
            
            # Calculate histogram
            hist, _ = np.histogram(window, bins=bins, range=(0, bins))
            
            # Normalize to get probabilities
            hist = hist.astype(np.float64)
            hist = hist / (np.sum(hist) + 1e-10)  # Add small epsilon to avoid division by zero
            
            # Calculate entropy: H = -Σ(p(x) * log2(p(x)))
            # Only consider non-zero probabilities
            non_zero = hist > 0
            if np.any(non_zero):
                entropy = -np.sum(hist[non_zero] * np.log2(hist[non_zero] + 1e-10))
                entropy_map[i, j] = entropy
            else:
                entropy_map[i, j] = 0.0
    
    return entropy_map


def calculate_block_entropy(
    image: np.ndarray,
    block_size: int = 4,
    bins: int = 256
) -> np.ndarray:
    """
    Calculate one entropy value per non-overlapping block.
    
    Parameters
    ----------
    image:
        2D grayscale image (values in [0, 1]).
    block_size:
        Side length of each block (e.g. 4 for 4x4).
    bins:
        Number of bins for histogram calculation.
        
    Returns
    -------
    Entropy per block, shape (n_blocks_y, n_blocks_x).
    """
    h, w = image.shape
    h_trim = (h // block_size) * block_size
    w_trim = (w // block_size) * block_size
    img = image[:h_trim, :w_trim]
    quantized = (img * (bins - 1)).astype(np.int32)
    n_y = h_trim // block_size
    n_x = w_trim // block_size
    entropy_blocks = np.zeros((n_y, n_x), dtype=np.float64)
    for i in range(n_y):
        for j in range(n_x):
            block = quantized[
                i * block_size : (i + 1) * block_size,
                j * block_size : (j + 1) * block_size
            ].flatten()
            hist, _ = np.histogram(block, bins=bins, range=(0, bins))
            hist = hist.astype(np.float64) / (np.sum(hist) + 1e-10)
            non_zero = hist > 0
            if np.any(non_zero):
                entropy_blocks[i, j] = -np.sum(
                    hist[non_zero] * np.log2(hist[non_zero] + 1e-10)
                )
    return entropy_blocks.astype(np.float32)


def calculate_local_entropy_fast(
    image: np.ndarray,
    window_size: int = 8,
    bins: int = 256
) -> np.ndarray:
    """
    Faster version using scipy's generic filter for entropy calculation.
    
    Parameters
    ----------
    image:
        2D grayscale image (values in [0, 1]).
    window_size:
        Size of the sliding window (e.g. 4 for 4x4). Default is 8.
    bins:
        Number of bins for histogram calculation. Default is 256.
        
    Returns
    -------
    Entropy map with same shape as input image.
    """
    # Quantize image to bins
    quantized = (image * (bins - 1)).astype(np.int32)
    
    def entropy_func(values):
        """Calculate entropy for a local window."""
        hist, _ = np.histogram(values, bins=bins, range=(0, bins))
        hist = hist.astype(np.float64)
        hist = hist / (np.sum(hist) + 1e-10)
        non_zero = hist > 0
        if np.any(non_zero):
            return -np.sum(hist[non_zero] * np.log2(hist[non_zero] + 1e-10))
        return 0.0
    
    # Use generic filter to apply entropy function to each window
    entropy_map = ndimage.generic_filter(
        quantized,
        entropy_func,
        size=window_size,
        mode='constant',
        cval=0
    )
    
    return entropy_map.astype(np.float32)


def analyze_entropy(
    image: np.ndarray,
    window_size: int = 8,
    bins: int = 256,
    use_fast: bool = True,
    block_based: bool = False,
    block_size: int = 4,
) -> np.ndarray:
    """
    Main function to calculate entropy heatmap from image.
    
    Parameters
    ----------
    image:
        2D numpy array representing the image.
    window_size:
        Size of the sliding window for local entropy (used if not block_based).
    bins:
        Number of bins for histogram calculation.
    use_fast:
        If True, use faster scipy-based implementation (used if not block_based).
    block_based:
        If True, compute one entropy per non-overlapping block (block_size x block_size).
    block_size:
        Block side length when block_based is True.
        
    Returns
    -------
    Entropy map: per-block grid (n_y, n_x) if block_based, else same shape as image.
    """
    if image.ndim != 2:
        raise ValueError(f"Image must be 2D, got shape {image.shape}")
    
    if block_based:
        print(f"Calculating block entropy (block_size={block_size}x{block_size}, bins={bins})...")
        entropy_map = calculate_block_entropy(image, block_size=block_size, bins=bins)
    else:
        print(f"Calculating local entropy (window_size={window_size}, bins={bins})...")
        if use_fast:
            entropy_map = calculate_local_entropy_fast(image, window_size, bins)
        else:
            entropy_map = calculate_local_entropy(image, window_size, bins)
    
    print(f"Entropy statistics:")
    print(f"  Min: {np.min(entropy_map):.4f}")
    print(f"  Max: {np.max(entropy_map):.4f}")
    print(f"  Mean: {np.mean(entropy_map):.4f}")
    print(f"  Std: {np.std(entropy_map):.4f}")
    
    return entropy_map


def display_entropy_heatmap(
    image: np.ndarray,
    entropy_map: np.ndarray,
    save_path: Optional[str] = None,
    block_size: int = 1,
) -> None:
    """
    Display the original image and entropy heatmap side by side.
    
    When block_size > 1, entropy_map is a per-block grid; it is expanded so each
    block is shown as a same-color patch (blocky heatmap like correlation view).
    Values are normalized to [0, 1]; the heatmap shows only colors; the colorbar
    on the right displays the normalized scale (0–1).
    
    Parameters
    ----------
    image:
        Original 2D image array.
    entropy_map:
        Entropy map: per-block (n_y, n_x) if block_size > 1, else full resolution.
    save_path:
        Optional path to save the figure.
    block_size:
        If > 1, entropy_map is block grid; expand so each value fills a block_size x block_size patch.
    """
    # Normalize entropy to [0, 1]
    e_min, e_max = np.min(entropy_map), np.max(entropy_map)
    if e_max > e_min:
        entropy_norm = (entropy_map - e_min) / (e_max - e_min)
    else:
        entropy_norm = np.zeros_like(entropy_map)

    if block_size > 1:
        # Expand block grid so each 4x4 block is one uniform color
        entropy_display = np.repeat(
            np.repeat(entropy_norm, block_size, axis=0),
            block_size,
            axis=1,
        )
        h_display, w_display = entropy_display.shape
        image = image[:h_display, :w_display]
    else:
        entropy_display = entropy_norm

    vmin, vmax = 0.0, 1.0
    # Label font sizes increased by 80% from default (~10) → ~18; suptitle 16 → 29
    title_fs = 18
    cbar_fs = 18
    suptitle_fs = 29

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image', fontsize=title_fs)
    axes[0].axis('off')

    # Entropy heatmap (blocky: one value per block, normalized 0-1)
    im1 = axes[1].imshow(
        entropy_display,
        cmap='plasma',
        interpolation='nearest',
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title('', fontsize=title_fs)
    axes[1].axis('off')
    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label('Entropy (0–1)', fontsize=cbar_fs)
    cbar1.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar1.ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'], fontsize=cbar_fs)

    # Overlay entropy on original image
    axes[2].imshow(image, cmap='gray', alpha=0.6)
    im2 = axes[2].imshow(
        entropy_display,
        cmap='plasma',
        alpha=0.7,
        interpolation='nearest',
        vmin=vmin,
        vmax=vmax,
    )
    axes[2].set_title('Entropy Overlay (normalized 0–1)', fontsize=title_fs)
    axes[2].axis('off')
    cbar2 = plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cbar2.set_label('Entropy (0–1)', fontsize=cbar_fs)
    cbar2.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar2.ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'], fontsize=cbar_fs)

    fig.suptitle('Image Entropy Analysis', fontsize=suptitle_fs, fontweight='bold')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()


def main() -> None:
    """Main entry point. Arguments hardcoded for the experiment."""
    # Hardcoded experiment arguments
    image_path = str(PYTHON_PROJECT_DIR / "16bit_png_samples/sample9.3758.png")
    bins = 256
    save_path = None

    if not pathlib.Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return

    # Load image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    print(f"Image shape: {image.shape}, dtype: {image.dtype}")

    # Calculate entropy per 4x4 block (one value per block)
    block_size = 4
    entropy_map = analyze_entropy(
        image,
        bins=bins,
        block_based=True,
        block_size=block_size,
    )

    # Display results: heatmap shows 4x4 blocks (one color per block)
    display_entropy_heatmap(
        image, entropy_map, save_path=save_path, block_size=block_size
    )
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Script to read and display a 2D binary matrix from an NPY file with bounding boxes overlay.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from typing import List, Tuple
from thermal_codec.paths import KOTLIN_DATA_DIR


def load_matrix(npy_file_path: str) -> np.ndarray:
    """
    Load a 2D matrix from an NPY file.
    
    Args:
        npy_file_path: Path to the .npy file
        
    Returns:
        2D numpy array
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file cannot be loaded
    """
    if not os.path.exists(npy_file_path):
        raise FileNotFoundError(f"File '{npy_file_path}' not found.")
    
    try:
        matrix = np.load(npy_file_path)
    except Exception as e:
        raise ValueError(f"Error loading NPY file: {e}")
    
    if matrix.ndim != 2:
        print(f"Warning: Expected 2D matrix, but got {matrix.ndim}D array with shape {matrix.shape}")
    
    return matrix


def parse_labels_file(labels_file_path: str) -> List[Tuple[float, float, float, float]]:
    """
    Parse labels file and extract bounding box coordinates.
    
    Format: class_id x_center y_center width height (all normalized 0-1)
    
    Args:
        labels_file_path: Path to the labels file
        
    Returns:
        List of bounding boxes as (x_center, y_center, width, height) tuples
    """
    if not os.path.exists(labels_file_path):
        raise FileNotFoundError(f"Labels file '{labels_file_path}' not found.")
    
    bounding_boxes = []
    
    try:
        with open(labels_file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    print(f"Warning: Skipping line {line_num} - invalid format")
                    continue
                
                # Skip class_id (first value), extract bbox coordinates
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                bounding_boxes.append((x_center, y_center, width, height))
    except Exception as e:
        raise ValueError(f"Error reading labels file: {e}")
    
    return bounding_boxes


def convert_to_pixel_coords(bbox: Tuple[float, float, float, float], 
                            image_width: int, image_height: int) -> Tuple[int, int, int, int]:
    """
    Convert normalized bounding box coordinates to pixel coordinates.
    
    Args:
        bbox: (x_center, y_center, width, height) in normalized coordinates (0-1)
        image_width: Width of the image in pixels
        image_height: Height of the image in pixels
        
    Returns:
        (x_min, y_min, x_max, y_max) in pixel coordinates
    """
    x_center, y_center, width, height = bbox
    
    # Convert to pixel coordinates
    x_center_px = x_center * image_width
    y_center_px = y_center * image_height
    width_px = width * image_width
    height_px = height * image_height
    
    # Calculate rectangle corners
    x_min = int(x_center_px - width_px / 2)
    y_min = int(y_center_px - height_px / 2)
    x_max = int(x_center_px + width_px / 2)
    y_max = int(y_center_px + height_px / 2)
    
    return (x_min, y_min, x_max, y_max)


def is_point_in_bbox(x: int, y: int, bbox_pixel: Tuple[int, int, int, int]) -> bool:
    """
    Check if a point is inside a bounding box.
    
    Args:
        x: X coordinate of the point
        y: Y coordinate of the point
        bbox_pixel: (x_min, y_min, x_max, y_max) in pixel coordinates
        
    Returns:
        True if point is inside the bounding box
    """
    x_min, y_min, x_max, y_max = bbox_pixel
    return x_min <= x < x_max and y_min <= y < y_max


def highlight_blocks_in_bboxes(matrix: np.ndarray, 
                               bounding_boxes: List[Tuple[float, float, float, float]],
                               block_size: int = 4) -> np.ndarray:
    """
    Create a colored overlay highlighting 4x4 blocks with value 1 that are inside bounding boxes.
    
    Args:
        matrix: 2D binary matrix
        bounding_boxes: List of bounding boxes in normalized coordinates
        block_size: Size of blocks to check (default 4)
        
    Returns:
        Colored overlay matrix (3 channels: R, G, B) with red blocks
    """
    height, width = matrix.shape
    
    # Convert bounding boxes to pixel coordinates
    bbox_pixels = []
    for bbox in bounding_boxes:
        bbox_pixel = convert_to_pixel_coords(bbox, width, height)
        bbox_pixels.append(bbox_pixel)
    
    # Create RGB overlay (start with grayscale representation)
    overlay = np.zeros((height, width, 3))
    overlay[:, :, 0] = matrix  # Red channel
    overlay[:, :, 1] = matrix  # Green channel
    overlay[:, :, 2] = matrix  # Blue channel
    
    # Find all 4x4 blocks with value 1 that are inside bounding boxes
    for block_y in range(0, height - block_size + 1, block_size):
        for block_x in range(0, width - block_size + 1, block_size):
            # Check if this block has value 1
            block = matrix[block_y:block_y + block_size, block_x:block_x + block_size]
            if np.all(block == 1):
                # Check if block center is inside any bounding box
                block_center_x = block_x + block_size // 2
                block_center_y = block_y + block_size // 2
                
                for bbox_pixel in bbox_pixels:
                    if is_point_in_bbox(block_center_x, block_center_y, bbox_pixel):
                        # Highlight this block in red
                        overlay[block_y:block_y + block_size, block_x:block_x + block_size, 0] = 1.0  # Red
                        overlay[block_y:block_y + block_size, block_x:block_x + block_size, 1] = 0.0  # No green
                        overlay[block_y:block_y + block_size, block_x:block_x + block_size, 2] = 0.0  # No blue
                        break
    
    return overlay


def count_block_colors(overlay: np.ndarray, block_size: int = 4) -> Tuple[int, int, int]:
    """
    Count red, white, and black blocks in the overlay by analyzing block colors.
    
    Args:
        overlay: RGB overlay matrix (3 channels)
        block_size: Size of blocks to analyze (default 4)
        
    Returns:
        Tuple of (red_blocks_count, white_blocks_count, black_blocks_count)
    """
    height, width = overlay.shape[:2]
    red_blocks = 0
    white_blocks = 0
    black_blocks = 0
    
    for block_y in range(0, height - block_size + 1, block_size):
        for block_x in range(0, width - block_size + 1, block_size):
            # Extract block RGB values
            block_r = overlay[block_y:block_y + block_size, block_x:block_x + block_size, 0]
            block_g = overlay[block_y:block_y + block_size, block_x:block_x + block_size, 1]
            block_b = overlay[block_y:block_y + block_size, block_x:block_x + block_size, 2]
            
            # Check if block is red (R=1, G=0, B=0)
            if np.all(block_r == 1.0) and np.all(block_g == 0.0) and np.all(block_b == 0.0):
                red_blocks += 1
            # Check if block is white (R=1, G=1, B=1)
            elif np.all(block_r == 1.0) and np.all(block_g == 1.0) and np.all(block_b == 1.0):
                white_blocks += 1
            # Check if block is black (R=0, G=0, B=0)
            elif np.all(block_r == 0.0) and np.all(block_g == 0.0) and np.all(block_b == 0.0):
                black_blocks += 1
    
    return red_blocks, white_blocks, black_blocks


def show_block_percentages_bar_chart(
    red_percent: float,
    white_percent: float,
    black_percent: float,
    *,
    figsize: Tuple[int, int] = (6, 4),
) -> None:
    categories = [" ", "  ", "   "]
    percentages = [red_percent, white_percent, black_percent]
    colors = ["red", "lightgray", "black"]

    fig_bar, ax_bar = plt.subplots(figsize=figsize)
    bars = ax_bar.bar(categories, percentages, color=colors)

    base_font_size = float(plt.rcParams.get("font.size", 10))
    bar_font_size = base_font_size * 1.8

    ax_bar.set_ylabel("Percentage of blocks", fontsize=bar_font_size)
    ax_bar.set_ylim(0, 100)

    # Make tick label sizing explicit (some styles/backends can ignore rcParams scaling)
    ax_bar.tick_params(axis="x", labelsize=bar_font_size)
    ax_bar.tick_params(axis="y", labelsize=bar_font_size)
    for tick in ax_bar.get_xticklabels():
        tick.set_fontsize(bar_font_size)
    for tick in ax_bar.get_yticklabels():
        tick.set_fontsize(bar_font_size)

    for bar, pct in zip(bars, percentages):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            pct,
            f"{pct:.2f}%",
            ha="center",
            va="bottom",
            fontsize=bar_font_size,
        )

    fig_bar.tight_layout()


def display_binary_matrix(npy_file_path: str, labels_file_path: str = None):
    """
    Read a 2D binary matrix from an NPY file and display it with highlighted blocks.
    
    Args:
        npy_file_path: Path to the .npy file containing the binary matrix
        labels_file_path: Optional path to labels file with bounding boxes
    """
    # Load matrix
    matrix = load_matrix(npy_file_path)
    
    # Apply transformation (if needed)
    matrix = np.rot90(np.fliplr(matrix))
    
    height, width = matrix.shape
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Display the matrix with highlighted blocks if labels file provided
    if labels_file_path:
        try:
            bounding_boxes = parse_labels_file(labels_file_path)
            overlay = highlight_blocks_in_bboxes(matrix, bounding_boxes)
            
            # Count block colors
            red_blocks, white_blocks, black_blocks = count_block_colors(overlay)
            total_blocks = red_blocks + white_blocks + black_blocks
            if total_blocks > 0:
                red_percent = (red_blocks / total_blocks) * 100
                white_percent = (white_blocks / total_blocks) * 100
                black_percent = (black_blocks / total_blocks) * 100
                print(f"Red blocks: {red_blocks} ({red_percent:.2f}%)")
                print(f"White blocks: {white_blocks} ({white_percent:.2f}%)")
                print(f"Black blocks: {black_blocks} ({black_percent:.2f}%)")
                print(f"Total blocks: {total_blocks}")
            else:
                print("No blocks found")
            
            im = ax.imshow(overlay, interpolation='nearest')
            
            # Create bar chart for block percentages
            if total_blocks > 0:
                show_block_percentages_bar_chart(red_percent, white_percent, black_percent)
        except Exception as e:
            print(f"Warning: Could not load bounding boxes: {e}")
            im = ax.imshow(matrix, cmap='gray', interpolation='nearest')
            plt.colorbar(im, ax=ax, label='Value')
    else:
        im = ax.imshow(matrix, cmap='gray', interpolation='nearest')
        plt.colorbar(im, ax=ax, label='Value')
        # Create overlay from the matrix to compute block statistics
        overlay = np.zeros((height, width, 3))
        overlay[:, :, 0] = matrix
        overlay[:, :, 1] = matrix
        overlay[:, :, 2] = matrix

        red_blocks, white_blocks, black_blocks = count_block_colors(overlay)
        total_blocks = red_blocks + white_blocks + black_blocks

        if total_blocks > 0:
            red_percent = (red_blocks / total_blocks) * 100
            white_percent = (white_blocks / total_blocks) * 100
            black_percent = (black_blocks / total_blocks) * 100
            print(f"Red blocks: {red_blocks} ({red_percent:.2f}%)")
            print(f"White blocks: {white_blocks} ({white_percent:.2f}%)")
            print(f"Black blocks: {black_blocks} ({black_percent:.2f}%)")
            print(f"Total blocks: {total_blocks}")

            # Create bar chart for block percentages (red will be 0 without labels)
            show_block_percentages_bar_chart(red_percent, white_percent, black_percent)
    
    # Add legend
    # black_patch = mpatches.Patch(color='black', label='Низькоінформативний')
    # white_patch = mpatches.Patch(color='white', label='Інформативний')
    # red_patch = mpatches.Patch(color='red', label='Обʼєктно-інформативний')
    # ax.legend(handles=[black_patch, white_patch, red_patch], loc='upper right', fontsize=14)
    
    ax.set_title(f'Binary Matrix: {os.path.basename(npy_file_path)}')
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # npy_file = str(KOTLIN_DATA_DIR / "informativenessMap/thermal_096_fb.npy")
    # labels_file = str(PYTHON_PROJECT_DIR / "codec/thermal_096/thermal_096.txt")

    # npy_file = str(KOTLIN_DATA_DIR / "informativenessMap/obj_022_01_D3_th_fb.npy")
    # labels_file = str(PYTHON_PROJECT_DIR / "codec/obj_022_01_D3_th/obj_022_01_D3_th.txt")

    npy_file = str(KOTLIN_DATA_DIR / "informativenessMap/obj_thermal_088_gen.npy")
    labels_file = str(PYTHON_PROJECT_DIR / "codec/obj_thermal_088/obj_thermal_088.txt")

    # npy_file = str(KOTLIN_DATA_DIR / "informativenessMap/inf_thermal_002_gen.npy")
    # labels_file = ""

    # npy_file = str(KOTLIN_DATA_DIR / "informativenessMap/thermal_100_fb.npy")
    # labels_file = ""

    display_binary_matrix(npy_file, labels_file)

import sys
import os
import matplotlib.pyplot as plt

# Add parent directory to Python path to allow importing modules from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np

from thermal_codec.data.masks.drop_pixels_by_mask import get_original_and_damaged_images
from thermal_codec.data.masks.restore_dropped_pixels_by_mask import restore_dropped_pixels_by_mask
from thermal_codec.visualization.visualize_matrix import display_matrix, display_matrices_side_by_side
from thermal_codec.paths import KOTLIN_DATA_DIR, PYTHON_PROJECT_DIR


def calculate_pixel_rmsd(original_matrix, modified_matrix):
    original_matrix = original_matrix.astype(float)
    modified_matrix = modified_matrix.astype(float)
    """
    Calculate RMSD (Root Mean Square Deviation) for each corresponding pixel between two 2D matrices.
    
    Parameters:
        original_matrix (np.ndarray): 2D array of original values.
        modified_matrix (np.ndarray): 2D array of modified values (same shape as original_matrix).
    
    Returns:
        np.ndarray: 2D array of the same shape containing RMSD values for each pixel.
                    For each pixel, RMSD = sqrt((original - modified)²)
    
    Raises:
        ValueError: If matrices have different shapes.
    """
    if original_matrix.shape != modified_matrix.shape:
        raise ValueError("original_matrix and modified_matrix must have the same shape")
    
    # Calculate pixel-wise RMSD: sqrt((original - modified)²)
    pixel_rmsd = np.sqrt((original_matrix - modified_matrix) ** 2)
    
    return pixel_rmsd


def calculate_rmsd(original_matrix, modified_matrix, segment_size=None, ignore_mask=None):
    """
    Calculate the Root Mean Square Deviation (RMSD) between two 2D matrices.
    Optionally, calculate block-wise RMSD if segment_size is provided.
    Optionally, ignore positions where ignore_mask == 1.

    Parameters:
        original_matrix (np.ndarray): 2D array of original values.
        modified_matrix (np.ndarray): 2D array of modified values (same shape as original_matrix).
        segment_size (int, optional): If provided, split matrices into blocks of this size and compute RMSD per block.
        ignore_mask (np.ndarray, optional): Binary 2D array (same shape) where 1 means ignore this position in calculation.

    Returns:
        tuple: (rmsd, rmsd_blocks) where rmsd is the overall RMSD value (float) and rmsd_blocks is the 2D array of block RMSDs (None if segment_size is None).
    """
    original_matrix = original_matrix.astype(float)
    modified_matrix = modified_matrix.astype(float)

    if original_matrix.shape != modified_matrix.shape:
        raise ValueError("original_matrix and modified_matrix must have the same shape")
    if ignore_mask is not None and ignore_mask.shape != original_matrix.shape:
        raise ValueError("ignore_mask must have the same shape as the input matrices")

    # Prepare mask for valid positions
    if ignore_mask is not None:
        valid_mask = (ignore_mask == 0)
    else:
        valid_mask = np.ones_like(original_matrix, dtype=bool)

    # Calculate overall RMSD
    diff = (original_matrix - modified_matrix)[valid_mask]
    if diff.size == 0:
        rmsd = np.nan
    else:
        rmsd = np.sqrt(np.mean(diff ** 2))

    # print(f"Overall RMSD: {rmsd}")

    # Calculate block-wise RMSD if segment_size is provided
    if segment_size is not None:
        h, w = original_matrix.shape
        out_h = (h + segment_size - 1) // segment_size
        out_w = (w + segment_size - 1) // segment_size
        rmsd_blocks = np.full((out_h, out_w), np.nan, dtype=float)
        for i in range(out_h):
            for j in range(out_w):
                y0 = i * segment_size
                y1 = min((i + 1) * segment_size, h)
                x0 = j * segment_size
                x1 = min((j + 1) * segment_size, w)
                block_valid = valid_mask[y0:y1, x0:x1]
                if not np.any(block_valid):
                    continue
                block_diff = (original_matrix[y0:y1, x0:x1] - modified_matrix[y0:y1, x0:x1])[block_valid]
                if block_diff.size == 0:
                    continue
                rmsd_blocks[i, j] = np.sqrt(np.mean(block_diff ** 2))
        # print(f"Block-wise RMSD shape: {rmsd_blocks.shape}")
        # print(f"Block-wise RMSD:\n{rmsd_blocks}")

        # Calculate statistics for valid RMSD blocks
        valid_blocks = rmsd_blocks[~np.isnan(rmsd_blocks)]
        if valid_blocks.size > 0:
            max_rmsd = np.max(valid_blocks)
            min_rmsd = np.min(valid_blocks)
            mean_rmsd = np.mean(valid_blocks)

            # Find positions of max and min values
            max_pos = np.unravel_index(np.nanargmax(rmsd_blocks), rmsd_blocks.shape)
            min_pos = np.unravel_index(np.nanargmin(rmsd_blocks), rmsd_blocks.shape)

            # print(f"Block-wise RMSD statistics:")
            # print(f"  Max RMSD: {max_rmsd:.6f} at position {max_pos}")
            # print(f"  Min RMSD: {min_rmsd:.6f} at position {min_pos}")
            # print(f"  Mean RMSD: {mean_rmsd:.6f}")
        else:
            print("No valid RMSD blocks found (all NaN)")
    else:
        rmsd_blocks = None
        print("No block-wise RMSD calculated (segment_size not provided)")

    return rmsd, rmsd_blocks


def load_informativeness_map(info_map_path, expected_shape):
    """
    Load informativeness map from a .npy file and validate its shape.

    Parameters:
        info_map_path (str): Path to the .npy file with informativeness ids.
        expected_shape (tuple): Expected 2D shape matching the images.

    Returns:
        np.ndarray: 2D array of informativeness ids as float.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the loaded map has an unexpected shape.
    """
    if not os.path.exists(info_map_path):
        raise FileNotFoundError(f"Informativeness map file not found: {info_map_path}")

    info_map = np.load(info_map_path)

    if info_map.shape != expected_shape:
        raise ValueError(
            f"Informativeness map shape {info_map.shape} does not match expected image shape {expected_shape}"
        )

    return info_map.astype(float)


def calculate_block_class_map(info_map, block_size=4):
    """
    Calculate per-block informativeness class ids (0, 1, 2) from a per-pixel map.

    The same tiling scheme as in calculate_rmsd is used: non-overlapping blocks
    of size block_size x block_size, rounded up at image borders.

    For each block, the average informativeness id is computed and mapped to
    a class according to:
        avg <= 0.5      -> class 0
        0.5 < avg <= 1.5 -> class 1
        avg > 1.5       -> class 2

    Parameters:
        info_map (np.ndarray): 2D array with per-pixel informativeness ids.
        block_size (int): Size of the square block.

    Returns:
        np.ndarray: 2D array of block class ids (float, values 0, 1, 2, or NaN)
                    with shape (ceil(h / block_size), ceil(w / block_size)).
    """
    if info_map.ndim != 2:
        raise ValueError(f"Informativeness map must be 2D, got shape {info_map.shape}")

    h, w = info_map.shape
    out_h = (h + block_size - 1) // block_size
    out_w = (w + block_size - 1) // block_size

    block_class_map = np.full((out_h, out_w), np.nan, dtype=float)

    for i in range(out_h):
        for j in range(out_w):
            y0 = i * block_size
            y1 = min((i + 1) * block_size, h)
            x0 = j * block_size
            x1 = min((j + 1) * block_size, w)

            block = info_map[y0:y1, x0:x1]
            if block.size == 0:
                continue

            avg_val = np.mean(block)

            if avg_val <= 0.5:
                cls = 0.0
            elif avg_val <= 1.5:
                cls = 1.0
            else:
                cls = 2.0

            block_class_map[i, j] = cls

    return block_class_map


def compute_class_rmsd_stats(rmsd_blocks, block_class_map, num_classes=3):
    """
    Compute average RMSD per informativeness class from block-wise RMSD and block classes.

    Parameters:
        rmsd_blocks (np.ndarray): 2D array of block-wise RMSD values (may contain NaN).
        block_class_map (np.ndarray): 2D array of block class ids (0, 1, 2 or NaN).
        num_classes (int): Number of classes (default 3 -> ids 0, 1, 2).

    Returns:
        dict: Mapping class_id -> average RMSD (float, may be NaN if no blocks).
    """
    if rmsd_blocks is None:
        raise ValueError("rmsd_blocks must not be None when computing class RMSD stats")

    if rmsd_blocks.shape != block_class_map.shape:
        raise ValueError(
            f"rmsd_blocks shape {rmsd_blocks.shape} does not match block_class_map shape {block_class_map.shape}"
        )

    stats = {}

    for cls in range(num_classes):
        mask = (~np.isnan(rmsd_blocks)) & (~np.isnan(block_class_map)) & (block_class_map == float(cls))
        values = rmsd_blocks[mask]
        if values.size > 0:
            stats[cls] = float(np.mean(values))
        else:
            stats[cls] = float("nan")

    return stats


def load_image_or_npy(path):
    """
    Load an image from either an image file (e.g., PNG) or a .npy array file.

    For .npy files, expects a 2D array. For image files, expects a 2D grayscale image.
    Returns a 2D NumPy array of dtype uint16.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        array = np.load(path)
        if array.ndim != 2:
            raise ValueError(f"Expected 2D array from '{path}', got shape {array.shape}")
        return array.astype("uint16")

    from PIL import Image

    image = Image.open(path)
    array = np.array(image).astype("uint16")
    if array.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image from '{path}', got shape {array.shape}")
    return array


def test_calculate_pixel_rmsd():
    """
    Test the calculate_pixel_rmsd function with simple and obvious examples.
    """
    print("=" * 50)
    print("TESTING calculate_pixel_rmsd FUNCTION")
    print("=" * 50)

    # Test 1: Identical matrices (RMSD should be 0 everywhere)
    print("\nTest 1: Identical matrices")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    pixel_rmsd = calculate_pixel_rmsd(original, modified)
    expected = np.zeros((3, 3))
    print(f"Expected shape: {expected.shape}, Got: {pixel_rmsd.shape}")
    print(f"Expected all zeros, Got:\n{pixel_rmsd}")
    assert pixel_rmsd.shape == expected.shape, f"Expected {expected.shape}, got {pixel_rmsd.shape}"
    assert np.all(pixel_rmsd == 0), f"Expected all zeros, got {pixel_rmsd}"

    # Test 2: Constant difference (RMSD should be constant everywhere)
    print("\nTest 2: Constant difference")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [2, 3, 4],  # +1 everywhere
        [5, 6, 7],
        [8, 9, 10]
    ])
    pixel_rmsd = calculate_pixel_rmsd(original, modified)
    expected = np.ones((3, 3))  # All differences are 1
    print(f"Expected shape: {expected.shape}, Got: {pixel_rmsd.shape}")
    print(f"Expected all ones, Got:\n{pixel_rmsd}")
    assert pixel_rmsd.shape == expected.shape, f"Expected {expected.shape}, got {pixel_rmsd.shape}"
    assert np.all(pixel_rmsd == 1), f"Expected all ones, got {pixel_rmsd}"

    # Test 3: Variable differences
    print("\nTest 3: Variable differences")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [3, 2, 1],  # +2, 0, -2
        [1, 5, 9],  # -3, 0, +3
        [7, 8, 9]   # 0, 0, 0
    ])
    pixel_rmsd = calculate_pixel_rmsd(original, modified)
    expected = np.array([
        [2, 0, 2],
        [3, 0, 3],
        [0, 0, 0]
    ])
    print(f"Expected shape: {expected.shape}, Got: {pixel_rmsd.shape}")
    print(f"Expected:\n{expected}")
    print(f"Got:\n{pixel_rmsd}")
    assert pixel_rmsd.shape == expected.shape, f"Expected {expected.shape}, got {pixel_rmsd.shape}"
    assert np.all(pixel_rmsd == expected), f"Expected {expected}, got {pixel_rmsd}"

    # Test 4: Different matrix sizes
    print("\nTest 4: Different matrix sizes")
    original = np.array([[1, 2], [3, 4]])
    modified = np.array([[1, 2, 3], [4, 5, 6]])
    try:
        pixel_rmsd = calculate_pixel_rmsd(original, modified)
        assert False, "Expected ValueError for different shapes"
    except ValueError as e:
        print(f"Correctly caught ValueError: {e}")

    print("\n" + "=" * 50)
    print("ALL calculate_pixel_rmsd TESTS PASSED!")
    print("=" * 50)


def test_calculate_rmsd():
    """
    Test the calculate_rmsd function with simple and obvious examples.
    """
    print("=" * 50)
    print("TESTING calculate_rmsd FUNCTION")
    print("=" * 50)

    # Test 1: Identical matrices (RMSD should be 0)
    print("\nTest 1: Identical matrices")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified)
    print(f"Expected RMSD: 0.0, Got: {rmsd}")
    assert rmsd == 0.0, f"Expected 0.0, got {rmsd}"

    # Test 2: Constant difference (RMSD should be the constant)
    print("\nTest 2: Constant difference")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [2, 3, 4],  # +1 everywhere
        [5, 6, 7],
        [8, 9, 10]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified)
    print(f"Expected RMSD: 1.0, Got: {rmsd}")
    assert abs(rmsd - 1.0) < 1e-10, f"Expected 1.0, got {rmsd}"

    # Test 3: Block-wise RMSD
    print("\nTest 3: Block-wise RMSD")
    original = np.array([
        [1,  2,  3,  4],
        [5,  6,  7,  8],
        [9,  10, 11, 12],
        [13, 14, 15, 16]
    ])
    modified = np.array([
        [2,  3,  4,  5],  # +1 everywhere
        [6,  7,  8,  9],
        [10, 11, 12, 13],
        [14, 15, 16, 17]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified, segment_size=2)
    print(f"Expected overall RMSD: 1.0, Got: {rmsd}")
    print(f"Expected block RMSD shape: (2, 2), Got: {rmsd_blocks.shape}")
    assert abs(rmsd - 1.0) < 1e-10, f"Expected 1.0, got {rmsd}"
    assert rmsd_blocks.shape == (2, 2), f"Expected (2, 2), got {rmsd_blocks.shape}"

    # Test 4: With ignore mask
    print("\nTest 4: With ignore mask")
    original = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    modified = np.array([
        [2, 3, 4],  # +1 everywhere
        [5, 6, 7],
        [8, 9, 10]
    ])
    ignore_mask = np.array([
        [0, 1, 0],  # Ignore position (0,1)
        [0, 0, 0],
        [0, 0, 0]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified, ignore_mask=ignore_mask)
    # Should be 1.0 since all differences are 1, but we ignore one position
    print(f"Expected RMSD: 1.0, Got: {rmsd}")
    assert abs(rmsd - 1.0) < 1e-10, f"Expected 1.0, got {rmsd}"

    # Test 5: Block-wise with ignore mask
    print("\nTest 5: Block-wise with ignore mask")
    original = np.array([
        [1,  2,  3,  4],
        [5,  6,  7,  8],
        [9,  10, 11, 12],
        [13, 14, 15, 16]
    ])
    modified = np.array([
        [2,  3,  4,  5],  # +1 everywhere
        [6,  7,  8,  9],
        [10, 11, 12, 13],
        [14, 15, 16, 17]
    ])
    ignore_mask = np.array([
        [1, 1, 0, 0],  # Ignore position (0,1)
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 1, 1]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified, segment_size=2, ignore_mask=ignore_mask)
    print(f"Expected overall RMSD: 1.0, Got: {rmsd}")
    print(f"Expected block RMSD shape: (2, 2), Got: {rmsd_blocks.shape}")
    assert abs(rmsd - 1.0) < 1e-10, f"Expected 1.0, got {rmsd}"
    assert rmsd_blocks.shape == (2, 2), f"Expected (2, 2), got {rmsd_blocks.shape}"
    print("Block RMSD values:")
    print(rmsd_blocks)

    # Test 6: Different values in different blocks
    print("\nTest 6: Different values in different blocks")
    original = np.array([
        [1,    1,    10,   10],
        [1,    1,    10,   10],
        [100,  100,  1000, 1000],
        [100,  100,  1000, 1000]
    ])
    modified = np.array([
        [2,    2,    11,   11],  # +1 everywhere
        [2,    2,    11,   11],
        [101,  101,  1001, 1001],
        [101,  101,  1001, 1001]
    ])
    rmsd, rmsd_blocks = calculate_rmsd(original, modified, segment_size=2)
    print(f"Expected overall RMSD: 1.0, Got: {rmsd}")
    print(f"Expected block RMSD shape: (2, 2), Got: {rmsd_blocks.shape}")
    assert abs(rmsd - 1.0) < 1e-10, f"Expected 1.0, got {rmsd}"
    assert rmsd_blocks.shape == (2, 2), f"Expected (2, 2), got {rmsd_blocks.shape}"

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED!")
    print("=" * 50)
    

def display_rmsd(original_image_path, restored_image_path, info_map_path=None):
    # TO ANALYZE RMSD FOR IMAGES BY PATH
    # original_image_path and restored_image_path can be either image files (e.g., PNG)
    # or .npy files containing a 2D array.

    original_image = load_image_or_npy(original_image_path)
    restored_image = load_image_or_npy(restored_image_path)

    exclusions_mask_path = str(KOTLIN_DATA_DIR / 'informativenessMap/sample9.3758_ex.npy')
    exclusions_mask = np.rot90(np.fliplr(np.load(exclusions_mask_path)))


    # original_image, damaged_image, exclusions_mask = get_original_and_damaged_images()
    # restored_image = restore_dropped_pixels_by_mask(damaged_image, exclusions_mask)
    
    rmsd, rmsd_blocks = calculate_rmsd(original_image, restored_image, 4)

    # Print summary statistics
    print(f"\nRMSD Analysis Summary:")
    print(f"  Overall RMSD: {rmsd:.6f}")
    print(f"  Block size: 4x4 pixels")
    print(f"  Number of blocks: {rmsd_blocks.shape[0]} x {rmsd_blocks.shape[1]}")

    # Filter out NaN values for histogram
    valid_rmsd_values = rmsd_blocks[~np.isnan(rmsd_blocks)]

    if valid_rmsd_values.size > 0:
        print(f"  Min block RMSD: {np.min(valid_rmsd_values):.6f}")
        print(f"  Max block RMSD: {np.max(valid_rmsd_values):.6f}")
        print(f"  Mean block RMSD: {np.mean(valid_rmsd_values):.6f}")

    # If informativeness map is provided, compute per-class RMSD over 4x4 blocks
    if info_map_path is not None:
        try:
            info_map = load_informativeness_map(info_map_path, expected_shape=original_image.shape)
            block_class_map = calculate_block_class_map(info_map, block_size=4)
            class_stats = compute_class_rmsd_stats(rmsd_blocks, block_class_map, num_classes=3)

            print("\nRMSD per informativeness class (4x4 blocks):")
            for cls in sorted(class_stats.keys()):
                value = class_stats[cls]
                if np.isnan(value):
                    print(f"  Class {cls}: NaN (no blocks)")
                else:
                    print(f"  Class {cls}: {value:.6f}")
        except Exception as e:
            print(f"Warning: failed to compute class-wise RMSD from map '{info_map_path}': {e}")

    # Prepare titles
    titles = [
        "Original Image",
        "Restored Image",
        "Exclusion Mask",
        "RMSD Blocks (4x4)"
    ]

    # Prepare colormaps - use 'gray' for images, 'viridis' for RMSD blocks
    cmaps = ['gray', 'gray', 'gray', 'inferno']

    # Display matrices side by side
    display_matrices_side_by_side(
        matrices=[original_image, restored_image, exclusions_mask, rmsd_blocks],
        titles=titles,
        cmaps=cmaps,
        figsize=(18, 6),  # Wider figure to accommodate 3 matrices
        show_colorbars=True,
        normalize=False,  # Don't normalize to preserve actual values
        show_values=False  # Don't show values to avoid clutter
    )

    # Also display the RMSD blocks separately with more detail
    print("\nDisplaying RMSD blocks with detailed information...")

    display_matrix(
        matrix=rmsd_blocks,
        title="RMSD Blocks Analysis (4x4 segments)",
        cmap='inferno',
        figsize=(10, 8),
        show_colorbar=True,
        colorbar_label='RMSD Value',
        normalize=False,
        show_values=True,  # Show actual RMSD values
        value_format='.1f',
        save_path='rmsd_blocks_detailed.png'
    )

    # Display histogram of RMSD values
    print("\nDisplaying RMSD blocks with histogram...")
    from thermal_codec.visualization.visualize_matrix import display_matrix_with_histogram

    if valid_rmsd_values.size > 0:
        display_matrix_with_histogram(
            matrix=rmsd_blocks,
            title="RMSD Blocks with Histogram",
            cmap='inferno',
            figsize=(15, 6),
            bins=20,
            save_path='rmsd_blocks_histogram.png'
        )
    else:
        print("Warning: No valid RMSD values found (all NaN)")

if __name__ == "__main__":
    FONT_SCALE = 1.8
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"] * FONT_SCALE})

    # Test the new pixel RMSD function
    # test_calculate_pixel_rmsd()
    # test_calculate_rmsd()

    original_image_path = str(PYTHON_PROJECT_DIR / 'codec/030_01_D2_th/030_01_D2_th.png')
    restored_image_path = str(PYTHON_PROJECT_DIR / 'codec/030_01_D2_th/restored.png')
    # restored_image_path = str(PYTHON_PROJECT_DIR / 'general_codecs_ir_test/sample_matrix_jp2_decoded.npy')
    # restored_image_path = str(PYTHON_PROJECT_DIR / 'general_codecs_ir_test/sample_matrix_hevc_decoded.npy')
    info_map_path = str(PYTHON_PROJECT_DIR / 'codec/030_01_D2_th/inf_map.npy')
    display_rmsd(original_image_path, restored_image_path, info_map_path)
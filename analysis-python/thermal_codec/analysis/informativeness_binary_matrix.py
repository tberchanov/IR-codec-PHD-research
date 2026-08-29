import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from thermal_codec.visualization.informativeness_heatmap import normalize_max_min
from thermal_codec.paths import KOTLIN_DATA_DIR


def threshold_binary_matrix(matrix: np.ndarray, percent: float) -> np.ndarray:
    """
    Returns a binary matrix where values above the given percentile threshold are 1, and below or equal are 0.
    Args:
        matrix (np.ndarray): 2D numpy array.
        percent (float): Percentile threshold (0-100).
    Returns:
        np.ndarray: Binary matrix of the same shape as input.
    """
    threshold = np.percentile(matrix, percent)
    return (matrix > threshold).astype(int)


def excluded_segments_binary_matrix(informativeness_binary_matrix: np.ndarray, segment_height: int = 4, segment_width: int = 4) -> np.ndarray:
    """
    Returns a binary matrix where segments (blocks) are marked as excluded (1.0) in a chessboard pattern,
    except where informativeness_binary_matrix is 1.0 (informative), which should always be 0.0 (not excluded).
    Args:
        informativeness_binary_matrix (np.ndarray): 2D binary numpy array (1.0 = informative, 0.0 = not informative)
        segment_height (int): Height of each segment (default 8)
        segment_width (int): Width of each segment (default 8)
    Returns:
        np.ndarray: Binary matrix of the same shape, where 1.0 = excluded, 0.0 = not excluded
    """
    rows, cols = informativeness_binary_matrix.shape
    mask = np.zeros_like(informativeness_binary_matrix, dtype=float)
    n_segments_y = rows // segment_height
    n_segments_x = cols // segment_width
    for seg_y in range(n_segments_y):
        for seg_x in range(n_segments_x):
            y0 = seg_y * segment_height
            y1 = y0 + segment_height
            x0 = seg_x * segment_width
            x1 = x0 + segment_width
            segment = informativeness_binary_matrix[y0:y1, x0:x1]
            # Only exclude if all values in the segment are not informative (all 0.0)
            if np.all(segment == 0.0):
                # Chessboard pattern: exclude if (seg_y + seg_x) % 2 == 0
                if (seg_y + seg_x) % 2 == 0:
                    mask[y0:y1, x0:x1] = 1.0
    return mask


if __name__ == '__main__':
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.0_combined.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.0_fb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.2739_fb.npy')
    fb_matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_fb.npy')
    sb_matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_sb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_combined.npy')
    # fb_matrix_path = str(KOTLIN_DATA_DIR / "highFrequenciesMatrix/thermal_085_fb.npy")
    # sb_matrix_path = str(KOTLIN_DATA_DIR / "highFrequenciesMatrix/thermal_085_sb.npy")


    # fb_matrix_path = str(KOTLIN_DATA_DIR / 'informativenessMap/sample9.3758_fb.npy')
    fb_matrix = np.load(fb_matrix_path)
    fb_matrix = np.rot90(np.fliplr(fb_matrix))
    #
    # sb_matrix_path = str(KOTLIN_DATA_DIR / 'informativenessMap/sample9.3758_sb.npy')
    sb_matrix = np.load(sb_matrix_path)
    sb_matrix = np.rot90(np.fliplr(sb_matrix))
    #
    gen_matrix_path = str(KOTLIN_DATA_DIR / 'informativenessMap/sample9.3758_gen.npy')
    gen_matrix = np.load(gen_matrix_path)
    gen_matrix = np.rot90(np.fliplr(gen_matrix))

    ex_matrix_path = str(KOTLIN_DATA_DIR / 'informativenessMap/sample9.3758_ex.npy')
    ex_matrix = np.load(ex_matrix_path)
    ex_matrix = np.rot90(np.fliplr(ex_matrix))


    normalized_fb_matrix = normalize_max_min(fb_matrix)
    normalized_sb_matrix = normalize_max_min(sb_matrix)
    informativeness_binary_matrix_fb = threshold_binary_matrix(normalized_fb_matrix, 80.0)
    informativeness_binary_matrix_sb = threshold_binary_matrix(normalized_sb_matrix, 99.8)

    # informativeness_binary_matrix_fb = fb_matrix
    # informativeness_binary_matrix_sb = sb_matrix

    # Combine both binary matrices: informativeness_map has 1s wherever either matrix has 1
    informativeness_map = np.logical_or(informativeness_binary_matrix_fb, informativeness_binary_matrix_sb).astype(int)
    # informativeness_map = gen_matrix

    exclusions_mask = excluded_segments_binary_matrix(informativeness_map)

    fig, axs = plt.subplots(1, 4, figsize=(24, 6))
    im0 = axs[0].imshow(informativeness_binary_matrix_fb, aspect='auto', cmap='gray')
    axs[0].set_title('Informativeness Binary Matrix FB')

    im1 = axs[1].imshow(informativeness_binary_matrix_sb, aspect='auto', cmap='gray')
    axs[1].set_title('Informativeness Binary Matrix SB')

    im2 = axs[2].imshow(informativeness_map, aspect='auto', cmap='gray')
    axs[2].set_title('Informativeness Map (Combined)')

    # Ex Matrix: not excluded (0) → green, excluded (1) → blue
    ex_cmap = mcolors.ListedColormap(['green', 'blue'])  # 0 → green, 1 → blue
    im3 = axs[3].imshow(exclusions_mask, aspect='auto', cmap=ex_cmap, vmin=0, vmax=1)
    axs[3].set_title('Ex Matrix')

    plt.tight_layout()
    plt.show()


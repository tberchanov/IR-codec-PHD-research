#

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from thermal_codec.paths import KOTLIN_DATA_DIR

# Perform max-min normalization
def normalize_max_min(matrix):
    min_val = np.min(matrix)
    max_val = np.max(matrix)
    return (matrix - min_val) / (max_val - min_val)


if __name__ == '__main__':
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.0_fb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_fb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/thermal_098_fb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_sb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.0_fb.npy')
    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_combined.npy')

    # matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.2739_fb.npy')
    matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.2739_sb.npy')


    matrix = np.load(matrix_path)
    matrix = np.rot90(np.fliplr(matrix))

    normalized_matrix = normalize_max_min(matrix)

    im = plt.imshow(matrix, aspect='auto', cmap='plasma')
    plt.xticks([])
    plt.yticks([])
    cbar = plt.colorbar(im)
    cbar.ax.tick_params(labelsize=18)

    plt.tight_layout()
    plt.show()

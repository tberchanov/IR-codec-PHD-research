import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from thermal_codec.analysis.informativeness_binary_matrix import threshold_binary_matrix, excluded_segments_binary_matrix
from thermal_codec.visualization.informativeness_heatmap import normalize_max_min
from thermal_codec.paths import KOTLIN_DATA_DIR


def drop_image_pixels_by_mask(image_matrix, to_drop_mask):
    """
    Drop image pixels based on a binary mask.
    
    Args:
        image_matrix: Input image matrix (numpy array)
        to_drop_mask: Binary mask where 1 indicates pixels to drop (set to 0)
    
    Returns:
        Modified image matrix with pixels dropped according to the mask
    
    Raises:
        ValueError: If image_matrix and to_drop_mask have different shapes
    """
    
    # Check if shapes match
    if image_matrix.shape != to_drop_mask.shape:
        raise ValueError(f"Shape mismatch: image_matrix shape {image_matrix.shape} != to_drop_mask shape {to_drop_mask.shape}")
    
    # Create a copy to avoid modifying the original
    result = image_matrix.copy()
    
    # Set pixels to zero where mask is 1
    result[to_drop_mask == 1] = 0
    
    return result

def get_original_and_damaged_images():
    image_path = str(KOTLIN_DATA_DIR / 'sample9.3758.png')
    frequencies_matrix_path = str(KOTLIN_DATA_DIR / 'highFrequenciesMatrix/sample9.3758_fb.npy')

    matrix = np.load(frequencies_matrix_path)
    matrix = np.rot90(np.fliplr(matrix))

    normalized_matrix = normalize_max_min(matrix)

    informativeness_binary_matrix = threshold_binary_matrix(normalized_matrix, 70)
    exclusions_mask = excluded_segments_binary_matrix(informativeness_binary_matrix)

    image = Image.fromarray(np.array(Image.open(image_path)).astype("uint16"))
    image_matrix = np.asarray(image)
    dropped_matrix = drop_image_pixels_by_mask(image_matrix, exclusions_mask)

    return image_matrix, dropped_matrix, exclusions_mask

if __name__ == '__main__':
    original_image, damaged_image, exclusions_mask = get_original_and_damaged_images()

    # display
    plt.imshow(damaged_image, cmap='gray')
    plt.show()

    
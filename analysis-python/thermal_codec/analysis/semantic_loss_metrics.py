import numpy as np
import math
from skimage.metrics import structural_similarity


def calculate_masked_rmsd(original: np.ndarray, modified: np.ndarray, mask: np.ndarray) -> float:
    """
    Calculate Root Mean Square Deviation (RMSD) only for pixels where mask is 1.
    
    Parameters:
    -----------
    original : np.ndarray
        Original 2D numpy matrix
    modified : np.ndarray
        Modified 2D numpy matrix
    mask : np.ndarray
        Binary mask matrix where 1 indicates pixels to include in RMSD calculation
        
    Returns:
    --------
    float
        RMSD value calculated only for masked pixels
        
    Raises:
    -------
    ValueError
        If input arrays have different shapes or mask is not binary
    """
    # Validate input shapes
    if original.shape != modified.shape or original.shape != mask.shape:
        raise ValueError("All input arrays must have the same shape")
    
    # Validate mask is binary
    if not np.array_equal(mask, mask.astype(bool)):
        raise ValueError("Mask must be a binary matrix (containing only 0 and 1)")
    
    # Extract pixels where mask is 1
    original_masked = original[mask == 1]
    modified_masked = modified[mask == 1]
    
    # Check if there are any pixels to calculate
    if len(original_masked) == 0:
        raise ValueError("Mask contains no pixels with value 1")
    
    # Convert to float64 to avoid integer overflow when calculating differences
    # (e.g., uint16 subtraction can wrap around: 0 - 1 = 65535)
    original_masked = original_masked.astype(np.float64)
    modified_masked = modified_masked.astype(np.float64)
    
    # Calculate squared differences for masked pixels
    squared_diff = (original_masked - modified_masked) ** 2
    
    # Calculate mean of squared differences
    mean_squared_diff = np.mean(squared_diff)
    
    # Return RMSD
    return np.sqrt(mean_squared_diff)



def calculate_masked_psnr(max_value: float, original: np.ndarray, modified: np.ndarray, mask: np.ndarray) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) only for pixels where mask is 1.
    
    Based on the formula: PSNR = 20 * log10(max / RMSE)
    where RMSE is calculated only for masked pixels.
    
    Parameters:
    -----------
    max_value : float
        Maximum possible pixel value (e.g., 255 for 8-bit, 65535 for 16-bit)
    original : np.ndarray
        Original 2D numpy matrix
    modified : np.ndarray
        Modified 2D numpy matrix
    mask : np.ndarray
        Binary mask matrix where 1 indicates pixels to include in PSNR calculation
        
    Returns:
    --------
    float
        PSNR value in decibels (dB) calculated only for masked pixels
        
    Raises:
    -------
    ValueError
        If input arrays have different shapes, mask is not binary, or max_value is <= 0
    """
    # Calculate masked RMSD first
    rmsd = calculate_masked_rmsd(original, modified, mask)
    
    if max_value <= 0:
        raise ValueError("max_value must be greater than 0")
    
    # Avoid division by zero
    if rmsd == 0:
        return float('inf')  # Perfect match, infinite PSNR
    
    # Calculate PSNR: 20 * log10(max / RMSE)
    return 20.0 * math.log10(max_value / rmsd)


def calculate_masked_ssim(original: np.ndarray, modified: np.ndarray, mask: np.ndarray, 
                          data_range: float = None) -> float:
    """
    Calculate Structural Similarity Index (SSIM) only for pixels where mask is 1.
    
    This implementation uses Option 2: zeros out non-masked pixels in both images
    and calculates SSIM on the full images. Note that non-masked pixels may still
    affect local window statistics used by SSIM.
    
    Parameters:
    -----------
    original : np.ndarray
        Original 2D numpy matrix
    modified : np.ndarray
        Modified 2D numpy matrix
    mask : np.ndarray
        Binary mask matrix where 1 indicates pixels to include in SSIM calculation
    data_range : float, optional
        The data range of the input image (distance between min and max possible values).
        If None, will be calculated as (max - min) of the original image.
        
    Returns:
    --------
    float
        SSIM value between 0 and 1 (1 indicates perfect similarity)
        
    Raises:
    -------
    ValueError
        If input arrays have different shapes, mask is not binary, or no masked pixels exist
    """
    # Validate input shapes
    if original.shape != modified.shape or original.shape != mask.shape:
        raise ValueError("All input arrays must have the same shape")
    
    # Validate mask is binary
    if not np.array_equal(mask, mask.astype(bool)):
        raise ValueError("Mask must be a binary matrix (containing only 0 and 1)")
    
    # Check if there are any pixels to calculate
    if np.sum(mask) == 0:
        raise ValueError("Mask contains no pixels with value 1")
    
    # Convert to float for SSIM calculation
    original_float = original.astype(float)
    modified_float = modified.astype(float)
    
    # Zero out non-masked pixels in both images
    original_masked = original_float.copy()
    modified_masked = modified_float.copy()
    original_masked[mask == 0] = 0
    modified_masked[mask == 0] = 0
    
    # Determine data_range if not provided
    if data_range is None:
        data_range = float(np.max(original) - np.min(original))
        if data_range == 0:
            data_range = 1.0  # Avoid division by zero
    
    # Calculate SSIM on the masked images
    ssim_value = structural_similarity(
        original_masked,
        modified_masked,
        data_range=data_range
    )
    
    return ssim_value


if __name__ == "__main__":
    # Demonstration of the calculate_masked_rmsd function
    
    # Create example matrices
    original = np.array([
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
        [90, 100, 110, 120],
    ])
    
    # Modified matrix with some changes
    modified = np.array([
        [12, 20, 28, 40],  # Changed at positions (0,0) and (0,2)
        [50, 62, 70, 78],  # Changed at positions (1,1) and (1,3)
        [90, 100, 110, 120],  # No changes
        [90, 100, 110, 120],  # No changes
    ])
    
    # Mask: only calculate RMSD for pixels in the first two rows
    mask = np.array([
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    
    # Calculate masked RMSD
    rmsd = calculate_masked_rmsd(original, modified, mask)
    
    print("Original matrix:")
    print(original)
    print("\nModified matrix:")
    print(modified)
    print("\nMask (1 = include in RMSD, 0 = exclude):")
    print(mask)
    print(f"\nMasked RMSD (only for pixels where mask == 1): {rmsd:.4f}")
    
    # Show which pixels were included in the calculation
    print("\nPixels included in RMSD calculation:")
    differences = original - modified
    print("Differences (original - modified):")
    print(differences)
    print("\nMasked differences (only where mask == 1):")
    masked_diff = differences[mask == 1]
    print(masked_diff)
    print(f"\nNumber of pixels included: {len(masked_diff)}")
    
    print("\n" + "="*60)
    print("PSNR Calculation Demonstration")
    print("="*60)
    
    # Calculate masked PSNR
    max_pixel_value = 255.0  # Assuming 8-bit images
    psnr_masked = calculate_masked_psnr(max_pixel_value, original, modified, mask)
    print(f"Masked PSNR (only for pixels where mask == 1): {psnr_masked:.4f} dB")
    
    # Show the relationship: PSNR = 20 * log10(max / RMSE)
    print(f"\nVerification:")
    print(f"  RMSE (masked): {rmsd:.4f}")
    print(f"  max_value: {max_pixel_value}")
    print(f"  PSNR = 20 * log10({max_pixel_value} / {rmsd:.4f}) = {psnr_masked:.4f} dB")
    
    print("\n" + "="*60)
    print("SSIM Calculation Demonstration")
    print("="*60)
    
    # Calculate masked SSIM
    # For this example, data_range is the difference between min and max
    data_range_ssim = float(np.max(original) - np.min(original))
    ssim_masked = calculate_masked_ssim(original, modified, mask, data_range=data_range_ssim)
    print(f"\nMasked SSIM (only for pixels where mask == 1): {ssim_masked:.6f}")
    print(f"  (SSIM ranges from -1 to 1, where 1 indicates perfect similarity)")
    print(f"  data_range used: {data_range_ssim}")
    
    # Show the masked images that were used for SSIM calculation
    print("\nMasked original (non-masked pixels set to 0):")
    original_masked_demo = original.copy().astype(float)
    original_masked_demo[mask == 0] = 0
    print(original_masked_demo)
    
    print("\nMasked modified (non-masked pixels set to 0):")
    modified_masked_demo = modified.copy().astype(float)
    modified_masked_demo[mask == 0] = 0
    print(modified_masked_demo)

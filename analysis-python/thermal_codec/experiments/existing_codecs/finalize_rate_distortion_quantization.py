"""
Finalize rate distortion quantization experiment by restoring zeroed pixels and recalculating metrics.

This script:
1. Reads encoded images from subfolders (q1, q1.0001, etc.)
2. Restores zeroed pixels using biharmonic inpainting
3. Recalculates PSNR and RMSD against the original image
4. Updates the CSV file with corrected metrics
"""

import csv
import math
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio

from thermal_codec.data.masks.restore_dropped_pixels_by_mask import restore_dropped_pixels_by_mask
from thermal_codec.analysis.rmsd_analysis import calculate_rmsd
from thermal_codec.paths import KOTLIN_DATA_DIR


def finalize_rate_distortion_quantization(experiment_dir, original_image_path):
    """
    Finalize rate distortion quantization experiment by restoring zeroed pixels and updating metrics.
    
    Parameters:
    -----------
    experiment_dir : str or Path
        Path to the rate distortion quantization experiment directory
        (e.g., /path/to/rate_distortion_quantization/sample9.3758)
    original_image_path : str or Path
        Path to the original PNG image for comparison
    
    Raises:
    -------
    FileNotFoundError
        If CSV file, original image, or any encoded image is missing
    ValueError
        If CSV structure is invalid, images have mismatched shapes, or other validation fails
    """
    experiment_dir = Path(experiment_dir)
    original_image_path = Path(original_image_path)
    
    # Fail first: Validate experiment directory exists
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Experiment directory does not exist: {experiment_dir}")
    
    if not experiment_dir.is_dir():
        raise ValueError(f"Path is not a directory: {experiment_dir}")
    
    # Fail first: Locate CSV file
    csv_path = experiment_dir / "rate_distortion_quantization.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Fail first: Validate original image exists
    if not original_image_path.exists():
        raise FileNotFoundError(f"Original image not found: {original_image_path}")
    
    # Load original image
    original_image = Image.fromarray(np.array(Image.open(original_image_path)).astype("uint16"))
    original_image_array = np.asarray(original_image)
    
    # Fail first: Validate original image is 16-bit
    if original_image_array.dtype != np.uint16:
        raise ValueError(f"Original image must be uint16, got {original_image_array.dtype}")
    
    original_shape = original_image_array.shape
    if len(original_shape) != 2:
        raise ValueError(f"Original image must be 2D grayscale, got shape {original_shape}")
    
    # Read CSV file
    rows = []
    fieldnames = None
    
    with open(csv_path, 'r', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        fieldnames = list(reader.fieldnames) if reader.fieldnames else []
        
        # Fail first: Validate required columns exist
        required_columns = ['outputSubfolder', 'psnr', 'rmsd']
        missing_columns = [col for col in required_columns if col not in fieldnames]
        if missing_columns:
            raise ValueError(
                f"CSV file missing required columns: {missing_columns}. "
                f"Found columns: {fieldnames}"
            )
        
        for row in reader:
            rows.append(row)
    
    # Fail first: Validate CSV has data rows
    if len(rows) == 0:
        raise ValueError(f"CSV file has no data rows: {csv_path}")
    
    # Determine image filename from first subfolder
    first_subfolder = rows[0].get('outputSubfolder')
    if not first_subfolder:
        raise ValueError(f"First row missing 'outputSubfolder' column")
    
    first_subfolder_path = experiment_dir / first_subfolder
    if not first_subfolder_path.exists():
        raise FileNotFoundError(f"Subfolder does not exist: {first_subfolder_path}")
    
    # Find PNG file in first subfolder (excluding restored_ prefixed files)
    png_files = [f for f in first_subfolder_path.glob("*.png") if not f.name.startswith("restored_")]
    if not png_files:
        raise FileNotFoundError(
            f"No PNG file found in subfolder (excluding restored_*): {first_subfolder_path}"
        )
    
    image_filename = png_files[0].name
    
    print(f"Processing {len(rows)} quantization coefficient(s)...")
    print(f"Using image filename: {image_filename}")
    print(f"Original image shape: {original_shape}")
    
    # Process each row
    for idx, row in enumerate(rows):
        output_subfolder = row.get('outputSubfolder')
        if not output_subfolder:
            raise ValueError(f"Row {idx + 1} missing 'outputSubfolder' column")
        
        print(f"\nProcessing {output_subfolder}...")
        
        # Fail first: Validate subfolder exists
        subfolder_path = experiment_dir / output_subfolder
        if not subfolder_path.exists():
            raise FileNotFoundError(f"Subfolder does not exist: {subfolder_path}")
        
        if not subfolder_path.is_dir():
            raise ValueError(f"Path is not a directory: {subfolder_path}")
        
        # Fail first: Validate encoded image exists
        encoded_image_path = subfolder_path / image_filename
        if not encoded_image_path.exists():
            raise FileNotFoundError(f"Encoded image not found: {encoded_image_path}")
        
        # Load encoded image
        encoded_image = Image.fromarray(np.array(Image.open(encoded_image_path)).astype("uint16"))
        encoded_image_array = np.asarray(encoded_image)
        
        # Fail first: Validate encoded image is 16-bit
        if encoded_image_array.dtype != np.uint16:
            raise ValueError(
                f"Encoded image must be uint16, got {encoded_image_array.dtype} "
                f"for {encoded_image_path}"
            )
        
        # Fail first: Validate shape matches original
        if encoded_image_array.shape != original_shape:
            raise ValueError(
                f"Image shape mismatch for {output_subfolder}: "
                f"encoded {encoded_image_array.shape} vs original {original_shape}"
            )
        
        # Create restoration mask: pixels with 0 values should be restored
        restoration_mask = (encoded_image_array == 0).astype(np.uint8)
        num_zeros = np.sum(restoration_mask)
        
        print(f"  Found {num_zeros} zeroed pixels to restore")
        
        # Restore dropped pixels
        if num_zeros > 0:
            restored_image_array = restore_dropped_pixels_by_mask(encoded_image_array, restoration_mask)
        else:
            # No zeros to restore, use original encoded image
            restored_image_array = encoded_image_array.copy()
            print(f"  No zeros found, skipping restoration")
        
        # Fail first: Validate restored image shape
        if restored_image_array.shape != original_shape:
            raise ValueError(
                f"Restored image shape mismatch for {output_subfolder}: "
                f"restored {restored_image_array.shape} vs original {original_shape}"
            )
        
        # Save restored image
        restored_filename = f"restored_{image_filename}"
        restored_path = subfolder_path / restored_filename
        restored_image = Image.fromarray(restored_image_array.astype("uint16"))
        restored_image.save(restored_path)
        print(f"  Saved restored image: {restored_path}")
        
        # Convert to float64 for calculations
        original_float = original_image_array.astype(np.float64)
        restored_float = restored_image_array.astype(np.float64)
        
        # Calculate PSNR
        data_range = 65535.0  # For 16-bit images
        psnr_value = peak_signal_noise_ratio(original_float, restored_float, data_range=data_range)
        
        # Calculate RMSD
        rmsd_value, _ = calculate_rmsd(original_image_array, restored_image_array)
        
        # Fail first: Validate RMSD is valid
        if math.isnan(rmsd_value):
            raise ValueError(f"RMSD calculation returned NaN for {output_subfolder}")
        
        # Update CSV row
        if math.isinf(psnr_value):
            row['psnr'] = "Infinity"
        else:
            row['psnr'] = psnr_value
        
        row['rmsd'] = rmsd_value
        
        print(f"  Updated metrics - PSNR: {row['psnr']}, RMSD: {rmsd_value:.6f}")
    
    # Write updated CSV
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"\n✓ Successfully finalized rate distortion quantization experiment")
    print(f"  Updated CSV: {csv_path}")
    print(f"  Processed {len(rows)} quantization coefficient(s)")


if __name__ == '__main__':
    finalize_rate_distortion_quantization(
        experiment_dir=str(KOTLIN_DATA_DIR / "rate_distortion_quantization/sample9.3758"),
        original_image_path=str(KOTLIN_DATA_DIR / "sample9.3758.png"),
    )
    pass


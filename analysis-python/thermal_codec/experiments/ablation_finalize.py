# In the folder "ablation_output_path" there is a csv file.
# Csv file has a row where "minisegmentsExclusion" is TRUE.
# Corresponding image, that was encoded with exclusion is stored in the directory "ablation_output/exclusion".
# The script should read this image, and finalize the decoding.
# Finalization logic should be based on the restore_dropped_pixels_by_mask.py.
# Firstly, the restoration mask should be created. The pixels with 0 values should be restored.
# Based on the restoration mask should be used restore_dropped_pixels_by_mask.
# The restored image should be saved to the directory "ablation_output/exclusion" with the name "finalized.png".
# After that, should be added a row to the csv file. The new row should be based on the values from the row with the tag "exclusion".
# The new row should have a tag "exclusion_finalized".
# In the new row should be recalculated psnr and rmsd.
# For the comparison should be used original_png_image_path. To read this image can be used Image.fromarray(np.array(Image.open(original_image_path)).astype("uint16"))

import csv
import os
import math
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio
from thermal_codec.analysis.ssim_analysis import calculate_ssim
from thermal_codec.data.masks.restore_dropped_pixels_by_mask import restore_dropped_pixels_by_mask
from thermal_codec.analysis.rmsd_analysis import calculate_rmsd
from thermal_codec.analysis.semantic_loss_metrics import (
    calculate_masked_rmsd,
    calculate_masked_psnr
)
from thermal_codec.paths import KOTLIN_DATA_DIR, PYTHON_PROJECT_DIR


def _update_row_with_masked_metrics(row, fieldnames, informative_rmsd, informative_psnr, 
                                     noninformative_rmsd, noninformative_psnr):
    """
    Helper function to update a CSV row with informative and non-informative metrics.
    
    Parameters:
    -----------
    row : dict
        The CSV row dictionary to update
    fieldnames : list
        List of CSV fieldnames (may be modified to add new columns)
    informative_rmsd : float
        Informative RMSD value
    informative_psnr : float
        Informative PSNR value (may be inf)
    noninformative_rmsd : float
        Non-informative RMSD value
    noninformative_psnr : float
        Non-informative PSNR value (may be inf)
    """
    # Update informative metrics
    row['informative_rmsd'] = informative_rmsd
    row['informative_psnr'] = "Infinity" if math.isinf(informative_psnr) else informative_psnr
    
    # Update non-informative metrics
    row['noninformative_rmsd'] = noninformative_rmsd
    row['noninformative_psnr'] = "Infinity" if math.isinf(noninformative_psnr) else noninformative_psnr
    
    # Ensure fieldnames include these columns
    metric_columns = ['informative_rmsd', 'informative_psnr',
                     'noninformative_rmsd', 'noninformative_psnr']
    for col in metric_columns:
        if col not in fieldnames:
            fieldnames.append(col)


def finalize_exclusion_ablation(ablation_output_path, original_png_image_path, quantized_png_image_path, informativeness_map):
    """
    Finalize exclusion ablation experiment by restoring dropped pixels and updating CSV.
    
    Parameters:
    -----------
    ablation_output_path : str or Path
        Path to the folder containing the CSV file
    original_png_image_path : str or Path
        Path to the original PNG image for comparison
    quantized_png_image_path : str or Path
        Path to the quantized PNG image for comparison
    """
    ablation_output_path = Path(ablation_output_path)
    original_png_image_path = Path(original_png_image_path)
    quantized_png_image_path = Path(quantized_png_image_path)
    exclusion_dir = ablation_output_path / "exclusion"
    
    # Find CSV file in ablation_output_path
    csv_files = list(ablation_output_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {ablation_output_path}")
    csv_path = csv_files[0]  # Use the first CSV file found
    
    # Read CSV file
    rows = []
    exclusion_row = None
    exclusion_row_index = None
    quantization_row_index = None
    
    with open(csv_path, 'r', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        # Convert fieldnames to list to allow modifications
        fieldnames = list(reader.fieldnames) if reader.fieldnames else []
        
        for idx, row in enumerate(reader):
            rows.append(row)
            # Check if this row has minisegmentsExclusion == true (lowercase boolean)
            minisegments_exclusion = row.get("minisegmentsExclusion", "").lower()
            if minisegments_exclusion == "true":
                exclusion_row = row.copy()
                exclusion_row_index = idx
            
            # Check if this row has tag == "quantization"
            tag_value = row.get("tag", "").lower()
            if tag_value == "quantization":
                quantization_row_index = idx
    
    if exclusion_row is None:
        raise ValueError(f"No row with minisegmentsExclusion=true found in {csv_path}")
    
    # Find the image file in exclusion directory
    # Try common image extensions
    image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif']
    exclusion_image_path = None
    
    # First, try to find image based on CSV row data (check common column names)
    for col_name in ['image', 'filename', 'image_path', 'image_name', 'file']:
        if col_name in exclusion_row and exclusion_row[col_name]:
            potential_name = exclusion_row[col_name]
            for ext in image_extensions:
                potential_path = exclusion_dir / f"{potential_name}{ext}"
                if potential_path.exists():
                    exclusion_image_path = potential_path
                    break
                # Also try without extension
                potential_path = exclusion_dir / potential_name
                if potential_path.exists():
                    exclusion_image_path = potential_path
                    break
            if exclusion_image_path:
                break
    
    # If not found, look for any PNG file in exclusion directory
    if exclusion_image_path is None:
        png_files = list(exclusion_dir.glob("*.png"))
        if png_files:
            # Exclude finalized.png if it exists
            png_files = [f for f in png_files if f.name != "finalized.png"]
            if png_files:
                exclusion_image_path = png_files[0]
    
    if exclusion_image_path is None or not exclusion_image_path.exists():
        raise FileNotFoundError(f"No image file found in {exclusion_dir}")
    
    # Read the exclusion image
    exclusion_image = Image.fromarray(np.array(Image.open(exclusion_image_path)).astype("uint16"))
    exclusion_image_array = np.asarray(exclusion_image)
    
    # Create restoration mask: pixels with 0 values should be restored (mask = 1 where image == 0)
    restoration_mask = (exclusion_image_array == 0).astype(np.uint8)
    
    # Restore dropped pixels
    restored_image_array = restore_dropped_pixels_by_mask(exclusion_image_array, restoration_mask)
    
    # Save restored image
    exclusion_dir.mkdir(parents=True, exist_ok=True)
    finalized_path = exclusion_dir / "finalized.png"
    restored_image = Image.fromarray(restored_image_array.astype("uint16"))
    restored_image.save(finalized_path)
    
    # Read original image for comparison
    original_image = Image.fromarray(np.array(Image.open(original_png_image_path)).astype("uint16"))
    original_image_array = np.asarray(original_image)
    
    # Read quantized image for comparison
    quantized_image = Image.fromarray(np.array(Image.open(quantized_png_image_path)).astype("uint16"))
    quantized_image_array = np.asarray(quantized_image)
    
    # Ensure images have the same shape
    if original_image_array.shape != restored_image_array.shape:
        raise ValueError(
            f"Image shape mismatch: original {original_image_array.shape} vs "
            f"restored {restored_image_array.shape}"
        )
    
    if original_image_array.shape != exclusion_image_array.shape:
        raise ValueError(
            f"Image shape mismatch: original {original_image_array.shape} vs "
            f"exclusion {exclusion_image_array.shape}"
        )
    
    if original_image_array.shape != quantized_image_array.shape:
        raise ValueError(
            f"Image shape mismatch: original {original_image_array.shape} vs "
            f"quantized {quantized_image_array.shape}"
        )
    
    # Load and prepare informativeness map
    informativeness_map_path = Path(informativeness_map)
    if not informativeness_map_path.exists():
        raise FileNotFoundError(f"Informativeness map not found: {informativeness_map_path}")
    
    informativeness_map_array = np.load(informativeness_map_path)
    informativeness_map_array = np.rot90(np.fliplr(informativeness_map_array))
    
    # Validate informativeness map shape matches image shape
    if informativeness_map_array.shape != original_image_array.shape:
        raise ValueError(
            f"Informativeness map shape mismatch: map {informativeness_map_array.shape} vs "
            f"image {original_image_array.shape}"
        )
    
    # Create masks: informative (1) and non-informative (0)
    informative_mask = (informativeness_map_array == 1).astype(np.uint8)
    noninformative_mask = (informativeness_map_array == 0).astype(np.uint8)
    
    # Validate masks have pixels
    if np.sum(informative_mask) == 0:
        raise ValueError("Informative mask contains no pixels (all zeros)")
    if np.sum(noninformative_mask) == 0:
        raise ValueError("Non-informative mask contains no pixels (all zeros)")
    
    # Convert to float64 for calculations
    original_float = original_image_array.astype(np.float64)
    restored_float = restored_image_array.astype(np.float64)
    exclusion_float = exclusion_image_array.astype(np.float64)
    quantized_float = quantized_image_array.astype(np.float64)
    
    # For 16-bit images, use fixed data_range of 65535 (2^16 - 1)
    data_range = 65535.0
    
    # Calculate SSIM between original and quantized image
    ssim_quantization_value = calculate_ssim(
        original_float,
        quantized_float,
        data_range
    )
    
    # Calculate SSIM between original and exclusion image (before restoration)
    ssim_exclusion_value = calculate_ssim(
        original_float,
        exclusion_float,
        data_range
    )
    
    # Calculate PSNR between original and restored image
    psnr_value = peak_signal_noise_ratio(original_float, restored_float, data_range=data_range)
    
    # Calculate RMSD between original and restored image
    rmsd_value, _ = calculate_rmsd(original_image_array, restored_image_array)
    
    # Calculate SSIM between original and restored image (after restoration)
    ssim_value = calculate_ssim(
        original_float,
        restored_float,
        data_range
    )
    
    # Calculate informative and non-informative metrics for quantized image
    max_value = 65535.0  # For 16-bit images
    
    quantized_informative_rmsd = calculate_masked_rmsd(
        original_image_array, quantized_image_array, informative_mask
    )
    quantized_informative_psnr = calculate_masked_psnr(
        max_value, original_image_array, quantized_image_array, informative_mask
    )
    
    quantized_noninformative_rmsd = calculate_masked_rmsd(
        original_image_array, quantized_image_array, noninformative_mask
    )
    quantized_noninformative_psnr = calculate_masked_psnr(
        max_value, original_image_array, quantized_image_array, noninformative_mask
    )
    
    # Calculate informative and non-informative metrics for exclusion_finalized image
    exclusion_finalized_informative_rmsd = calculate_masked_rmsd(
        original_image_array, restored_image_array, informative_mask
    )
    exclusion_finalized_informative_psnr = calculate_masked_psnr(
        max_value, original_image_array, restored_image_array, informative_mask
    )
    
    exclusion_finalized_noninformative_rmsd = calculate_masked_rmsd(
        original_image_array, restored_image_array, noninformative_mask
    )
    exclusion_finalized_noninformative_psnr = calculate_masked_psnr(
        max_value, original_image_array, restored_image_array, noninformative_mask
    )
    
    # Create new row based on exclusion row
    new_row = exclusion_row.copy()
    
    # Update tag column (tag column exists in the CSV)
    if 'tag' in new_row:
        new_row['tag'] = "exclusion_finalized"
    else:
        new_row['tag'] = "exclusion_finalized"
        if 'tag' not in fieldnames:
            fieldnames = list(fieldnames) + ['tag']
    
    # Update PSNR and RMSD (stored as numbers, but PSNR can be "Infinity" string)
    if 'psnr' in new_row:
        # Write "Infinity" as string if infinite, otherwise as number
        new_row['psnr'] = "Infinity" if math.isinf(psnr_value) else psnr_value
    elif 'PSNR' in new_row:
        new_row['PSNR'] = "Infinity" if math.isinf(psnr_value) else psnr_value
    else:
        new_row['psnr'] = "Infinity" if math.isinf(psnr_value) else psnr_value
        if 'psnr' not in fieldnames:
            fieldnames = list(fieldnames) + ['psnr']
    
    if 'rmsd' in new_row:
        new_row['rmsd'] = rmsd_value
    elif 'RMSD' in new_row:
        new_row['RMSD'] = rmsd_value
    else:
        new_row['rmsd'] = rmsd_value
        if 'rmsd' not in fieldnames:
            fieldnames = list(fieldnames) + ['rmsd']
    
    # Update SSIM in the existing quantization row (SSIM between original and quantized image)
    if quantization_row_index is not None:
        quantization_row_in_list = rows[quantization_row_index]
        if 'ssim' in quantization_row_in_list:
            quantization_row_in_list['ssim'] = ssim_quantization_value
        elif 'SSIM' in quantization_row_in_list:
            quantization_row_in_list['SSIM'] = ssim_quantization_value
        else:
            quantization_row_in_list['ssim'] = ssim_quantization_value
            if 'ssim' not in fieldnames:
                fieldnames = list(fieldnames) + ['ssim']
        
        # Update quantization row with informative and non-informative metrics
        _update_row_with_masked_metrics(
            quantization_row_in_list,
            fieldnames,
            quantized_informative_rmsd,
            quantized_informative_psnr,
            quantized_noninformative_rmsd,
            quantized_noninformative_psnr
        )
    
    # Update SSIM in the existing exclusion row (SSIM between original and exclusion image)
    if exclusion_row_index is not None:
        exclusion_row_in_list = rows[exclusion_row_index]
        if 'ssim' in exclusion_row_in_list:
            exclusion_row_in_list['ssim'] = ssim_exclusion_value
        elif 'SSIM' in exclusion_row_in_list:
            exclusion_row_in_list['SSIM'] = ssim_exclusion_value
        else:
            exclusion_row_in_list['ssim'] = ssim_exclusion_value
            if 'ssim' not in fieldnames:
                fieldnames = list(fieldnames) + ['ssim']
    
    # Update SSIM in the new row (SSIM between original and restored image)
    if 'ssim' in new_row:
        new_row['ssim'] = ssim_value
    elif 'SSIM' in new_row:
        new_row['SSIM'] = ssim_value
    else:
        new_row['ssim'] = ssim_value
        if 'ssim' not in fieldnames:
            fieldnames = list(fieldnames) + ['ssim']
    
    # Update exclusion_finalized row with informative and non-informative metrics
    _update_row_with_masked_metrics(
        new_row,
        fieldnames,
        exclusion_finalized_informative_rmsd,
        exclusion_finalized_informative_psnr,
        exclusion_finalized_noninformative_rmsd,
        exclusion_finalized_noninformative_psnr
    )
    
    # Update minisegmentsExclusion to false (lowercase) for the new row
    if 'minisegmentsExclusion' in new_row:
        new_row['minisegmentsExclusion'] = "false"
    
    # Add new row to CSV
    rows.append(new_row)
    
    # Write updated CSV
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"Finalized exclusion ablation:")
    print(f"  Restored image saved to: {finalized_path}")
    print(f"  PSNR (original vs restored): {psnr_value:.6f} dB")
    print(f"  RMSD (original vs restored): {rmsd_value:.6f}")
    print(f"  SSIM (original vs quantized): {ssim_quantization_value:.6f}")
    print(f"  SSIM (original vs exclusion): {ssim_exclusion_value:.6f}")
    print(f"  SSIM (original vs restored): {ssim_value:.6f}")
    print(f"\n  Quantized metrics:")
    print(f"    Informative - RMSD: {quantized_informative_rmsd:.6f}, "
          f"PSNR: {quantized_informative_psnr:.6f} dB")
    print(f"    Non-informative - RMSD: {quantized_noninformative_rmsd:.6f}, "
          f"PSNR: {quantized_noninformative_psnr:.6f} dB")
    print(f"\n  Exclusion finalized metrics:")
    print(f"    Informative - RMSD: {exclusion_finalized_informative_rmsd:.6f}, "
          f"PSNR: {exclusion_finalized_informative_psnr:.6f} dB")
    print(f"    Non-informative - RMSD: {exclusion_finalized_noninformative_rmsd:.6f}, "
          f"PSNR: {exclusion_finalized_noninformative_psnr:.6f} dB")
    print(f"  Updated CSV: {csv_path}")

if __name__ == '__main__':
    # image_name = "sample9.3758"
    # image_name = "sample9.2739"
    # image_name = "sample"
    # image_name = "sample9.0"
    # image_name = "sample9.5073"
    # finalize_exclusion_ablation(
    #     ablation_output_path=str(KOTLIN_DATA_DIR / f"ablation/{image_name}"),
    #     original_png_image_path=str(KOTLIN_DATA_DIR / f"{image_name}.png"),
    #     quantized_png_image_path=str(KOTLIN_DATA_DIR / f"ablation/{image_name}/quantization/{image_name}.png"),
    #     informativeness_map=str(KOTLIN_DATA_DIR / f"ablation/{image_name}/informativeness_map.npy"),
    # )

    # image_name = "thermal_085"
    # image_name = "thermal_096"
    # image_name = "thermal_097"
    image_name = "thermal_098"
    finalize_exclusion_ablation(
        ablation_output_path=str(KOTLIN_DATA_DIR / f"ablation/{image_name}"),
        original_png_image_path=str(PYTHON_PROJECT_DIR / f"16bit_converted/{image_name}.png"),
        quantized_png_image_path=str(KOTLIN_DATA_DIR / f"ablation/{image_name}/quantization/{image_name}.png"),
        informativeness_map=str(KOTLIN_DATA_DIR / f"ablation/{image_name}/informativeness_map.npy"),
    )

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from thermal_codec.paths import KOTLIN_DATA_DIR


def calculate_ablation_average(ablation_folder_path: str) -> None:
    """
    Calculate average values across ablation experiment CSV files.
    
    Analyzes all CSV files in 1-level subfolders of the ablation folder,
    calculates averages for each experiment tag (excluding infinities and strings),
    and saves the result to ablation_results_averaged.csv in the ablation folder.
    
    Args:
        ablation_folder_path: Path to the ablation folder containing subfolders with CSV files
        
    Raises:
        FileNotFoundError: If ablation folder doesn't exist
        ValueError: If no CSV files found, structure mismatch, or other validation failures
    """
    # Fail-first: Validate ablation folder exists
    ablation_path = Path(ablation_folder_path)
    if not ablation_path.exists():
        raise FileNotFoundError(f"Ablation folder does not exist: {ablation_folder_path}")
    
    if not ablation_path.is_dir():
        raise ValueError(f"Path is not a directory: {ablation_folder_path}")
    
    # Fail-first: Find all 1-level subfolders
    subfolders = [f for f in ablation_path.iterdir() if f.is_dir()]
    if not subfolders:
        raise ValueError(f"No subfolders found in ablation folder: {ablation_folder_path}")
    
    # Fail-first: Find CSV files in each subfolder
    csv_files = []
    csv_file_paths = []
    for subfolder in subfolders:
        csv_path = subfolder / "ablation_results.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing ablation_results.csv in subfolder: {subfolder}")
        csv_file_paths.append(csv_path)
    
    if not csv_file_paths:
        raise ValueError(f"No CSV files found in subfolders of: {ablation_folder_path}")
    
    # Fail-first: Load and validate all CSV files have same structure
    dataframes = []
    expected_columns = None
    
    for csv_path in csv_file_paths:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise ValueError(f"Failed to read CSV file {csv_path}: {e}")
        
        # Fail-first: Validate CSV structure
        if expected_columns is None:
            expected_columns = list(df.columns)
            if 'tag' not in expected_columns:
                raise ValueError(f"CSV file missing 'tag' column: {csv_path}")
        else:
            if list(df.columns) != expected_columns:
                raise ValueError(
                    f"CSV structure mismatch in {csv_path}. "
                    f"Expected columns: {expected_columns}, "
                    f"Found: {list(df.columns)}"
                )
        
        # Fail-first: Validate tag column exists and is not empty
        if df['tag'].isna().any() or df['tag'].empty:
            raise ValueError(f"CSV file has empty or missing tags: {csv_path}")
        
        dataframes.append(df)
    
    # Fail-first: Validate all CSVs have same tags
    first_tags = set(dataframes[0]['tag'].values)
    for i, df in enumerate(dataframes[1:], start=1):
        current_tags = set(df['tag'].values)
        if current_tags != first_tags:
            raise ValueError(
                f"Tag mismatch: CSV {i+1} has different tags. "
                f"Expected: {first_tags}, Found: {current_tags}"
            )
    
    # Get column dtypes from first dataframe to identify boolean columns
    first_df = dataframes[0]
    boolean_columns = set()
    for col in expected_columns:
        if col != 'tag' and first_df[col].dtype == bool:
            boolean_columns.add(col)
    
    # Group data by tag and calculate averages
    all_tags = dataframes[0]['tag'].values
    averaged_rows = []
    unrounded_averages = {}  # Store unrounded values for percentage calculations
    
    for tag in all_tags:
        # Collect all rows with this tag from all dataframes
        tag_rows = [df[df['tag'] == tag].iloc[0] for df in dataframes]
        
        # Build averaged row
        averaged_row = {}
        unrounded_averages[tag] = {}
        
        # Handle each column
        for col in expected_columns:
            if col == 'tag':
                averaged_row[col] = tag
            elif col in boolean_columns:
                # Boolean column: validate consistency, then use first value
                values = [row[col] for row in tag_rows]
                bool_values = []
                for v in values:
                    if pd.notna(v):
                        if isinstance(v, (bool, np.bool_)):
                            bool_values.append(bool(v))
                        elif isinstance(v, str):
                            bool_values.append(v.lower() == 'true')
                        elif isinstance(v, (int, float, np.integer, np.floating)):
                            # Handle numeric 0/1 as boolean
                            bool_values.append(bool(v))
                
                if not bool_values:
                    averaged_row[col] = ''
                else:
                    # Fail-first: Validate all boolean values are the same
                    if len(set(bool_values)) > 1:
                        raise ValueError(
                            f"Inconsistent boolean values for tag '{tag}', column '{col}': {values}"
                        )
                    # Convert back to lowercase string for consistency with CSV format
                    averaged_row[col] = str(bool_values[0]).lower()
            else:
                # Numeric column: calculate average, skipping infinities and strings
                values = [row[col] for row in tag_rows]
                numeric_values = []
                for v in values:
                    if pd.isna(v) or v == '':
                        continue
                    
                    # Skip infinities
                    if isinstance(v, (int, float)):
                        if np.isinf(v):
                            continue
                        numeric_values.append(float(v))
                    elif isinstance(v, str):
                        # Try to convert string to float, skip if not numeric
                        try:
                            float_val = float(v)
                            if np.isinf(float_val):
                                continue
                            numeric_values.append(float_val)
                        except (ValueError, TypeError):
                            # Skip non-numeric strings
                            continue
                
                # Calculate average if we have valid numeric values
                if numeric_values:
                    unrounded_value = np.mean(numeric_values)
                    unrounded_averages[tag][col] = unrounded_value
                    averaged_row[col] = round(unrounded_value, 3)
                else:
                    # No valid numeric values, keep empty
                    averaged_row[col] = ''
        
        averaged_rows.append(averaged_row)
    
    # Create output DataFrame
    result_df = pd.DataFrame(averaged_rows, columns=expected_columns)
    
    # Calculate compressionRate % change between consecutive experiments
    # Order: nothing -> bifurcation -> diff -> lCorrection -> quantization -> exclusion_finalized
    # Skip "exclusion"
    experiment_order = ['nothing', 'bifurcation', 'diff', 'lCorrection', 'quantization', 'exclusion_finalized']
    
    # Create a dictionary mapping tags to compressionRate values (using unrounded values)
    tag_to_compression_rate = {}
    for tag in unrounded_averages:
        if 'compressionRate' in unrounded_averages[tag]:
            tag_to_compression_rate[tag] = unrounded_averages[tag]['compressionRate']
    
    # Calculate percentage changes and add to rows
    compression_rate_pct_changes = []
    for row in averaged_rows:
        tag = row['tag']
        pct_change = ''
        
        if tag in experiment_order:
            tag_index = experiment_order.index(tag)
            if tag_index > 0:
                # Calculate change from previous experiment
                prev_tag = experiment_order[tag_index - 1]
                current_rate = tag_to_compression_rate.get(tag)
                prev_rate = tag_to_compression_rate.get(prev_tag)
                
                if current_rate is not None and prev_rate is not None and prev_rate != 0:
                    pct_change = round(((current_rate - prev_rate) / prev_rate) * 100, 3)
        
        compression_rate_pct_changes.append(pct_change)
    
    # Add the new column to the DataFrame
    result_df['compressionRate % change'] = compression_rate_pct_changes
    
    # Calculate psnr % change: quantization -> exclusion_finalized (using unrounded values)
    tag_to_psnr = {}
    for tag in unrounded_averages:
        if 'psnr' in unrounded_averages[tag]:
            tag_to_psnr[tag] = unrounded_averages[tag]['psnr']
    
    # Calculate percentage changes for psnr
    psnr_pct_changes = []
    for row in averaged_rows:
        tag = row['tag']
        pct_change = ''
        
        if tag == 'exclusion_finalized':
            # Calculate change from quantization
            quantization_psnr = tag_to_psnr.get('quantization')
            exclusion_finalized_psnr = tag_to_psnr.get('exclusion_finalized')
            
            if quantization_psnr is not None and exclusion_finalized_psnr is not None and quantization_psnr != 0:
                pct_change = round(((exclusion_finalized_psnr - quantization_psnr) / quantization_psnr) * 100, 3)
        
        psnr_pct_changes.append(pct_change)
    
    # Add the new column to the DataFrame
    result_df['psnr % change'] = psnr_pct_changes
    
    # Calculate rmsd % change: quantization -> exclusion_finalized (using unrounded values)
    tag_to_rmsd = {}
    for tag in unrounded_averages:
        if 'rmsd' in unrounded_averages[tag]:
            tag_to_rmsd[tag] = unrounded_averages[tag]['rmsd']
    
    # Calculate percentage changes for rmsd
    rmsd_pct_changes = []
    for row in averaged_rows:
        tag = row['tag']
        pct_change = ''
        
        if tag == 'exclusion_finalized':
            # Calculate change from quantization
            quantization_rmsd = tag_to_rmsd.get('quantization')
            exclusion_finalized_rmsd = tag_to_rmsd.get('exclusion_finalized')
            
            if quantization_rmsd is not None and exclusion_finalized_rmsd is not None and quantization_rmsd != 0:
                pct_change = round(((exclusion_finalized_rmsd - quantization_rmsd) / quantization_rmsd) * 100, 3)
        
        rmsd_pct_changes.append(pct_change)
    
    # Add the new column to the DataFrame
    result_df['rmsd % change'] = rmsd_pct_changes
    
    # Calculate ssim % change: quantization -> exclusion_finalized (using unrounded values)
    tag_to_ssim = {}
    for tag in unrounded_averages:
        if 'ssim' in unrounded_averages[tag]:
            tag_to_ssim[tag] = unrounded_averages[tag]['ssim']
    
    # Calculate percentage changes for ssim
    ssim_pct_changes = []
    for row in averaged_rows:
        tag = row['tag']
        pct_change = ''
        
        if tag == 'exclusion_finalized':
            # Calculate change from quantization
            quantization_ssim = tag_to_ssim.get('quantization')
            exclusion_finalized_ssim = tag_to_ssim.get('exclusion_finalized')
            
            if quantization_ssim is not None and exclusion_finalized_ssim is not None and quantization_ssim != 0:
                pct_change = round(((exclusion_finalized_ssim - quantization_ssim) / quantization_ssim) * 100, 3)
        
        ssim_pct_changes.append(pct_change)
    
    # Add the new column to the DataFrame
    result_df['ssim % change'] = ssim_pct_changes
    
    # Save to ablation folder
    output_path = ablation_path / "ablation_results_averaged.csv"
    result_df.to_csv(output_path, index=False)
    
    print(f"Successfully created averaged results: {output_path}")
    print(f"Processed {len(csv_file_paths)} CSV files from {len(subfolders)} subfolders")
    print(f"Averaged {len(all_tags)} experiment tags")

if __name__ == '__main__':
    calculate_ablation_average(str(KOTLIN_DATA_DIR / 'ablation'))
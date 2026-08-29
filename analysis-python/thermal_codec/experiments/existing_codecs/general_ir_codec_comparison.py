from PIL import Image
import imagecodecs
import numpy as np
import os
import matplotlib.pyplot as plt
import subprocess
import tempfile
from thermal_codec.paths import KOTLIN_DATA_DIR, PYTHON_PROJECT_DIR


def write_matrix_to_jxr(quality: float, matrix, outputJxrPath):
    jpegxr_data = imagecodecs.jpegxr_encode(matrix, hasalpha=False, photometric=imagecodecs.JPEGXR.PI.W0, level=quality)
    with open(outputJxrPath, "wb") as f:
        f.write(jpegxr_data)

def write_matrix_to_jp2(quality, matrix, outputJp2Path):
    Image.fromarray(matrix, 'I;16').save(outputJp2Path, "JPEG2000", quality_mode="dB", quality_layers=[quality])


def read_matrix_from_jxr(jxr_path):
    """Read a JXR file and return as numpy array."""
    with open(jxr_path, "rb") as f:
        jpegxr_data = f.read()
    return imagecodecs.jpegxr_decode(jpegxr_data)


def read_matrix_from_jp2(jp2_path):
    """Read a JP2 file and return as numpy array."""
    img = Image.open(jp2_path)
    return np.array(img).astype(np.uint16)


def write_matrix_to_hevc(quality, matrix, outputHevcPath):
    """
    Write matrix to HEVC format using ffmpeg.
    
    Args:
        quality: Quality parameter (CRF value, typically 0-51, lower is better quality)
                 For consistency, we'll use a scale similar to other codecs
        matrix: Input matrix to encode (16-bit grayscale)
        outputHevcPath: Output file path (.hevc or .h265)
    """
    # Create temporary PNG file for input
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_png:
        tmp_png_path = tmp_png.name
    
    try:
        # Save matrix as 16-bit PNG
        img = Image.fromarray(matrix, 'I;16')
        img.save(tmp_png_path)
        
        # Convert quality to CRF (Constant Rate Factor) for HEVC
        # CRF range: 0-51, where lower is better quality
        # If quality is already in CRF range (0-51), use it directly
        # Otherwise, map from 0-100 scale to CRF range
        if 0 <= quality <= 51:
            # Assume it's already a CRF value
            crf = quality
        elif quality < 0:
            crf = 51  # Worst quality
        elif quality > 100:
            crf = 0   # Best quality (lossless-like)
        else:
            # Map 0-100 to CRF 51-0 (inverse relationship)
            # For practical use, map to reasonable CRF range (18-32)
            # Quality 0 -> CRF 32 (lower quality), Quality 100 -> CRF 18 (higher quality)
            crf = 32 - (quality / 100) * 14  # Maps to CRF range 18-32
        
        # Use ffmpeg to encode 16-bit grayscale PNG to HEVC
        # -pix_fmt gray16le: 16-bit little-endian grayscale
        # -c:v libx265: HEVC codec
        # -crf: Constant Rate Factor for quality control
        # -preset medium: encoding speed vs compression tradeoff
        cmd = [
            'ffmpeg', '-y',  # -y to overwrite output file
            '-i', tmp_png_path,
            '-pix_fmt', 'gray16le',
            '-c:v', 'libx265',
            '-crf', str(int(crf)),
            '-preset', 'medium',
            outputHevcPath
        ]
        
        # Run ffmpeg, suppress output
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg encoding failed: {result.stderr}")
            
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_png_path):
            os.remove(tmp_png_path)


def read_matrix_from_hevc(hevc_path):
    """
    Read a HEVC file and return as numpy array.
    
    Args:
        hevc_path: Path to HEVC file
    
    Returns:
        np.ndarray: Decoded 16-bit grayscale matrix
    """
    # Create temporary PNG file for output
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_png:
        tmp_png_path = tmp_png.name
    
    try:
        # Use ffmpeg to decode HEVC to 16-bit PNG
        cmd = [
            'ffmpeg', '-y',  # -y to overwrite output file
            '-i', hevc_path,
            '-pix_fmt', 'gray16le',
            '-frames:v', '1',  # Extract first frame only
            tmp_png_path
        ]
        
        # Run ffmpeg, suppress output
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg decoding failed: {result.stderr}")
        
        # Read the decoded PNG
        img = Image.open(tmp_png_path)
        matrix = np.array(img).astype(np.uint16)
        
        # Ensure it's 2D (grayscale)
        if len(matrix.shape) == 3:
            matrix = matrix[:, :, 0]
        
        return matrix
        
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_png_path):
            os.remove(tmp_png_path)


def calculate_rmsd(original_matrix, decoded_matrix):
    """Calculate Root Mean Square Deviation between two matrices."""
    original_matrix = original_matrix.astype(float)
    decoded_matrix = decoded_matrix.astype(float)
    
    if original_matrix.shape != decoded_matrix.shape:
        raise ValueError("Matrices must have the same shape")
    
    diff = original_matrix - decoded_matrix
    rmsd = np.sqrt(np.mean(diff ** 2))
    return rmsd


def calculate_compression_coefficient(matrix, compressed_file_path, bit_depth=16, verbose=False):
    """
    Calculate compression coefficient as raw image size / compressed file size.
    
    Args:
        matrix: Original image matrix (2D numpy array)
        compressed_file_path: Path to the compressed file
        bit_depth: Bit depth of the image (default: 16 for IR images)
        verbose: If True, return detailed info dict instead of just coefficient
    
    Returns:
        float or dict: Compression coefficient, or dict with detailed info if verbose=True
    """
    # Calculate raw image size in bytes
    height, width = matrix.shape
    raw_image_size_bytes = (height * width * bit_depth) / 8
    
    # Get compressed file size in bytes
    if not os.path.exists(compressed_file_path):
        raise FileNotFoundError(f"Compressed file not found: {compressed_file_path}")
    
    compressed_file_size_bytes = os.path.getsize(compressed_file_path)
    
    if compressed_file_size_bytes == 0:
        raise ValueError(f"Compressed file is empty: {compressed_file_path}")
    
    # Calculate compression coefficient
    compression_coefficient = raw_image_size_bytes / compressed_file_size_bytes
    
    if verbose:
        return {
            'compression_coefficient': compression_coefficient,
            'raw_size_bytes': raw_image_size_bytes,
            'compressed_size_bytes': compressed_file_size_bytes,
            'height': height,
            'width': width,
            'bit_depth': bit_depth
        }
    
    return compression_coefficient


def calculate_block_rmsd(original_matrix, decoded_matrix, block_size=4):
    """
    Calculate block-wise RMSD between two matrices.
    
    Args:
        original_matrix: Original 2D matrix
        decoded_matrix: Decoded 2D matrix (same shape as original)
        block_size: Size of each block (default: 4)
    
    Returns:
        np.ndarray: 2D array where each element is the RMSD for that block
    """
    original_matrix = original_matrix.astype(float)
    decoded_matrix = decoded_matrix.astype(float)
    
    if original_matrix.shape != decoded_matrix.shape:
        raise ValueError("Matrices must have the same shape")
    
    h, w = original_matrix.shape
    out_h = (h + block_size - 1) // block_size
    out_w = (w + block_size - 1) // block_size
    rmsd_blocks = np.full((out_h, out_w), np.nan, dtype=float)
    
    for i in range(out_h):
        for j in range(out_w):
            y0 = i * block_size
            y1 = min((i + 1) * block_size, h)
            x0 = j * block_size
            x1 = min((j + 1) * block_size, w)
            
            # Extract blocks
            original_block = original_matrix[y0:y1, x0:x1]
            decoded_block = decoded_matrix[y0:y1, x0:x1]
            
            # Calculate RMSD for this block
            block_diff = original_block - decoded_block
            if block_diff.size > 0:
                rmsd_blocks[i, j] = np.sqrt(np.mean(block_diff ** 2))
    
    return rmsd_blocks


def display_comparison_grid(original, jp2_decoded, jxr_decoded, hevc_decoded,
                           jp2_rmsd_blocks, jxr_rmsd_blocks, hevc_rmsd_blocks,
                           block_size=4):
    """
    Display a 2x4 grid comparing original images and RMSD heatmaps.
    
    Row 1: Original image, JP2 decoded, JXR decoded, HEVC decoded
    Row 2: Empty cell, JP2 RMSD heatmap, JXR RMSD heatmap, HEVC RMSD heatmap
    
    Args:
        original: Original image matrix
        jp2_decoded: JP2 decoded image matrix
        jxr_decoded: JXR decoded image matrix
        hevc_decoded: HEVC decoded image matrix
        jp2_rmsd_blocks: Block-wise RMSD for JP2
        jxr_rmsd_blocks: Block-wise RMSD for JXR
        hevc_rmsd_blocks: Block-wise RMSD for HEVC
        block_size: Size of blocks used for RMSD calculation
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Row 1: Images
    # Original image
    im0 = axes[0, 0].imshow(original, cmap='gray', vmin=0, vmax=65535)
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    
    # JP2 decoded image
    im1 = axes[0, 1].imshow(jp2_decoded, cmap='gray', vmin=0, vmax=65535)
    axes[0, 1].set_title('JP2 Decoded', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # JXR decoded image
    im2 = axes[0, 2].imshow(jxr_decoded, cmap='gray', vmin=0, vmax=65535)
    axes[0, 2].set_title('JXR Decoded', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # HEVC decoded image
    im3 = axes[0, 3].imshow(hevc_decoded, cmap='gray', vmin=0, vmax=65535)
    axes[0, 3].set_title('HEVC Decoded', fontsize=12, fontweight='bold')
    axes[0, 3].axis('off')
    plt.colorbar(im3, ax=axes[0, 3], fraction=0.046, pad=0.04)
    
    # Row 2: RMSD heatmaps
    # Empty cell
    axes[1, 0].axis('off')
    
    # JP2 RMSD heatmap
    im4 = axes[1, 1].imshow(jp2_rmsd_blocks, cmap='inferno', interpolation='nearest')
    axes[1, 1].set_title(f'JP2 RMSD Heatmap ({block_size}x{block_size} blocks)', 
                        fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    cbar4 = plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cbar4.set_label('RMSD', rotation=270, labelpad=15)
    
    # JXR RMSD heatmap
    im5 = axes[1, 2].imshow(jxr_rmsd_blocks, cmap='inferno', interpolation='nearest')
    axes[1, 2].set_title(f'JXR RMSD Heatmap ({block_size}x{block_size} blocks)', 
                         fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    cbar5 = plt.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)
    cbar5.set_label('RMSD', rotation=270, labelpad=15)
    
    # HEVC RMSD heatmap
    im6 = axes[1, 3].imshow(hevc_rmsd_blocks, cmap='inferno', interpolation='nearest')
    axes[1, 3].set_title(f'HEVC RMSD Heatmap ({block_size}x{block_size} blocks)', 
                         fontsize=12, fontweight='bold')
    axes[1, 3].axis('off')
    cbar6 = plt.colorbar(im6, ax=axes[1, 3], fraction=0.046, pad=0.04)
    cbar6.set_label('RMSD', rotation=270, labelpad=15)
    
    # Use same scale for all heatmaps for fair comparison
    vmin = min(np.nanmin(jp2_rmsd_blocks), np.nanmin(jxr_rmsd_blocks), np.nanmin(hevc_rmsd_blocks))
    vmax = max(np.nanmax(jp2_rmsd_blocks), np.nanmax(jxr_rmsd_blocks), np.nanmax(hevc_rmsd_blocks))
    im4.set_clim(vmin, vmax)
    im5.set_clim(vmin, vmax)
    im6.set_clim(vmin, vmax)
    
    plt.tight_layout()
    plt.show()


def display_heatmaps_sequentially(jp2_rmsd_blocks, jxr_rmsd_blocks, hevc_rmsd_blocks, block_size=4):
    """Display JP2, JXR, and HEVC RMSD heatmaps in separate figures sequentially."""
    heatmaps = [
        ("JP2 RMSD Heatmap", jp2_rmsd_blocks),
        ("JXR RMSD Heatmap", jxr_rmsd_blocks),
        ("HEVC RMSD Heatmap", hevc_rmsd_blocks),
    ]

    # Use shared vmin/vmax to keep color scale consistent across all heatmaps
    vmin = min(np.nanmin(jp2_rmsd_blocks), np.nanmin(jxr_rmsd_blocks), np.nanmin(hevc_rmsd_blocks))
    vmax = max(np.nanmax(jp2_rmsd_blocks), np.nanmax(jxr_rmsd_blocks), np.nanmax(hevc_rmsd_blocks))

    for title, data in heatmaps:
        fig, ax = plt.subplots(figsize=(10, 8))
        # Use aspect='auto' and the same colorbar pattern as in display_matrix
        im = ax.imshow(data, cmap='inferno', interpolation='nearest',
                       vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_title(f"{title} ({block_size}x{block_size} blocks)")
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('RMSD', rotation=270, labelpad=15)
        plt.tight_layout()
        plt.show()


def read_matrix_from_png(png_path):
    """Read a 16-bit monochrome PNG image and return as numpy array.
    
    Args:
        png_path: Path to the PNG file
    
    Returns:
        np.ndarray: A uint16 matrix representing the image
    """
    img = Image.open(png_path)
    matrix = np.array(img).astype(np.uint16)
    
    # If image has multiple channels, convert to grayscale by taking first channel
    # or if it's RGB, convert to grayscale
    if len(matrix.shape) == 3:
        # For RGB/RGBA images, convert to grayscale
        if matrix.shape[2] == 3 or matrix.shape[2] == 4:
            # Use luminance formula or just take first channel for simplicity
            matrix = matrix[:, :, 0]
        else:
            matrix = matrix[:, :, 0]
    
    return matrix


def generate_sample_matrix(height=128, width=128):
    """Generate a sample 16-bit matrix with a diagonal gradient pattern.
    
    Args:
        height: Height of the matrix (default: 128)
        width: Width of the matrix (default: 128)
    
    Returns:
        np.ndarray: A uint16 matrix with gradient pattern from 0 to 65535
    """
    sample_matrix = np.zeros((height, width), dtype=np.uint16)
    
    # Create a gradient pattern from 0 to 65535 (max uint16 value)
    for i in range(height):
        for j in range(width):
            # Create a diagonal gradient pattern
            value = ((i + j) * 65535) // (height + width - 2)
            sample_matrix[i, j] = np.clip(value, 0, 65535)
    
    return sample_matrix


def main():
    ###### Params
    # png_path = str(KOTLIN_DATA_DIR / "sample9.3758.png")
    # quality_jxr = 0.001
    # quality_jp2 = 32.55
    # quality_hevc = 34

    # png_path = str(KOTLIN_DATA_DIR / "sample9.2739.png")

    # RMSD: 1160+-
    # quality_jxr = 0.001
    # quality_jp2 = 36
    # quality_hevc = 37

    # RMSD: 520+-
    # quality_jxr = 0.129
    # quality_jp2 = 43
    # quality_hevc = 26

    # TODO remove Target rmsd 526, target compression rate 8


    # png_path = str(KOTLIN_DATA_DIR / "sample9.0.png")
    # quality_jxr = 0.001
    # quality_jp2 = 37
    # quality_hevc = 36
    ######


    png_path = str(PYTHON_PROJECT_DIR / "16bit_converted/030_01_D2_th.png")

    # Target RMSD 1067
    # quality_jxr = 0.001
    # quality_jp2 = 35
    # quality_hevc = 35

    # Target RMSD 1730
    # quality_jxr = 0.000001
    # quality_jp2 = 32.5
    # quality_hevc = 39

    # Target RMSD of object segments 667 for JP2
    quality_jxr = 0.000001
    quality_jp2 = 43
    quality_hevc = 39

    # png_path = str(PYTHON_PROJECT_DIR / "16bit_converted/inf_thermal_002.png")
    # quality_jxr = 0.000001
    # quality_jp2 = 34
    # quality_hevc = 39

    # png_path = str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_100.png")
    # quality_jxr = 0.000001
    # quality_jp2 = 42
    # quality_hevc = 39

#######
    # png_path = str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_019.png")
    # # Target RMSD 1100
    # quality_jxr = 0.001
    # quality_jp2 = 36
    # quality_hevc = 37


    # Read the 16-bit monochrome PNG image
    sample_matrix = read_matrix_from_png(png_path)
    
    # Ensure output directory exists
    output_dir = str(PYTHON_PROJECT_DIR / "general_codecs_ir_test")
    os.makedirs(output_dir, exist_ok=True)


    # Save using write_matrix_to_jxr
    jxr_path = os.path.join(output_dir, "sample_matrix.jxr")
    write_matrix_to_jxr(quality=quality_jxr, matrix=sample_matrix, outputJxrPath=jxr_path)
    print(f"Saved JXR file to: {jxr_path}")
    
    # Save using write_matrix_to_jp2
    jp2_path = os.path.join(output_dir, "sample_matrix.jp2")
    write_matrix_to_jp2(quality=quality_jp2, matrix=sample_matrix, outputJp2Path=jp2_path)
    print(f"Saved JP2 file to: {jp2_path}")
    
    # Save using write_matrix_to_hevc
    hevc_path = os.path.join(output_dir, "sample_matrix.hevc")
    # Use quality parameter that maps to reasonable CRF value
    # For consistency, using similar quality value (will be converted to CRF internally)
    write_matrix_to_hevc(quality=quality_hevc, matrix=sample_matrix, outputHevcPath=hevc_path)
    print(f"Saved HEVC file to: {hevc_path}")

    # Paths for saving decoded matrices as NumPy arrays
    jxr_decoded_npy_path = os.path.join(output_dir, "sample_matrix_jxr_decoded.npy")
    jp2_decoded_npy_path = os.path.join(output_dir, "sample_matrix_jp2_decoded.npy")
    hevc_decoded_npy_path = os.path.join(output_dir, "sample_matrix_hevc_decoded.npy")
    
    # Calculate compression coefficients
    print("\nCalculating compression coefficients...")
    print(f"Image dimensions: {sample_matrix.shape[0]}x{sample_matrix.shape[1]} pixels")
    print(f"Bit depth: 16 bits per pixel")
    
    # Get detailed info for diagnostics
    jxr_info = calculate_compression_coefficient(sample_matrix, jxr_path, bit_depth=16, verbose=True)
    jp2_info = calculate_compression_coefficient(sample_matrix, jp2_path, bit_depth=16, verbose=True)
    hevc_info = calculate_compression_coefficient(sample_matrix, hevc_path, bit_depth=16, verbose=True)
    
    jxr_compression = jxr_info['compression_coefficient']
    jp2_compression = jp2_info['compression_coefficient']
    hevc_compression = hevc_info['compression_coefficient']
    
    print(f"\nRaw image size: {jxr_info['raw_size_bytes']:,.0f} bytes ({jxr_info['raw_size_bytes']/1024/1024:.2f} MB)")
    print(f"\nCompressed file sizes:")
    print(f"  JXR:  {jxr_info['compressed_size_bytes']:,.0f} bytes ({jxr_info['compressed_size_bytes']/1024:.2f} KB) - Quality level: {quality_jxr}")
    print(f"  JP2:  {jp2_info['compressed_size_bytes']:,.0f} bytes ({jp2_info['compressed_size_bytes']/1024:.2f} KB) - Quality: {quality_jp2} dB")
    print(f"  HEVC: {hevc_info['compressed_size_bytes']:,.0f} bytes ({hevc_info['compressed_size_bytes']/1024:.2f} KB) - Quality (CRF): {quality_hevc}")
    
    print(f"\nCompression Coefficients (Raw Size / Compressed Size):")
    print(f"  JXR:  {jxr_compression:.2f}x")
    print(f"  JP2:  {jp2_compression:.2f}x")
    print(f"  HEVC: {hevc_compression:.2f}x")
    
    # Read back the images and calculate RMSD
    print("\nCalculating RMSD...")
    
    # Read JXR and calculate RMSD
    jxr_decoded = read_matrix_from_jxr(jxr_path)
    np.save(jxr_decoded_npy_path, jxr_decoded)
    jxr_rmsd = calculate_rmsd(sample_matrix, jxr_decoded)
    print(f"JXR RMSD: {jxr_rmsd:.6f}")
    print(f"Saved JXR decoded matrix to: {jxr_decoded_npy_path}")
    
    # Read JP2 and calculate RMSD
    jp2_decoded = read_matrix_from_jp2(jp2_path)
    np.save(jp2_decoded_npy_path, jp2_decoded)
    jp2_rmsd = calculate_rmsd(sample_matrix, jp2_decoded)
    print(f"JP2 RMSD: {jp2_rmsd:.6f}")
    print(f"Saved JP2 decoded matrix to: {jp2_decoded_npy_path}")
    
    # Read HEVC and calculate RMSD
    hevc_decoded = read_matrix_from_hevc(hevc_path)
    np.save(hevc_decoded_npy_path, hevc_decoded)
    hevc_rmsd = calculate_rmsd(sample_matrix, hevc_decoded)
    print(f"HEVC RMSD: {hevc_rmsd:.6f}")
    print(f"Saved HEVC decoded matrix to: {hevc_decoded_npy_path}")
    
    # Calculate block-wise RMSD for heatmaps
    block_size = 4
    print(f"\nCalculating block-wise RMSD (block size: {block_size}x{block_size})...")
    jp2_rmsd_blocks = calculate_block_rmsd(sample_matrix, jp2_decoded, block_size=block_size)
    jxr_rmsd_blocks = calculate_block_rmsd(sample_matrix, jxr_decoded, block_size=block_size)
    hevc_rmsd_blocks = calculate_block_rmsd(sample_matrix, hevc_decoded, block_size=block_size)
    
    # Display comparison grid
    print("Displaying comparison grid...")
    display_comparison_grid(sample_matrix, jp2_decoded, jxr_decoded, hevc_decoded,
                           jp2_rmsd_blocks, jxr_rmsd_blocks, hevc_rmsd_blocks,
                           block_size=block_size)
    
    # After the combined figure, show each RMSD heatmap separately in sequence
    print("Displaying individual RMSD heatmaps sequentially...")
    display_heatmaps_sequentially(jp2_rmsd_blocks, jxr_rmsd_blocks, hevc_rmsd_blocks, block_size=block_size)


if __name__ == "__main__":
    main()


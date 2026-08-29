import numpy as np
from PIL import Image
from thermal_codec.paths import PYTHON_PROJECT_DIR


def convert_8bit_rgb_to_16bit_grayscale(
    input_path: str,
    output_path: str,
    strategy: str = 'shift',
) -> None:
    """
    Convert an 8-bit RGB or grayscale PNG/BMP image to a 16-bit grayscale PNG.

    Args:
        input_path: Path to the original 8-bit RGB/grayscale PNG or BMP image
        output_path: Path where the 16-bit grayscale PNG will be saved
        strategy: Conversion strategy - 'shift' (left-shift by 8 bits), 'linear' (linear scaling), or 'lsb_noise' (linear scaling with random noise in LSB 8 bits)
        noise_factor: Degree of noise for 'lsb_noise' strategy (0.0 = no noise, 1.0 = full noise based on pixel values)
    """
    # Load the original RGB image
    img = Image.open(input_path)
    
    # Convert RGB to grayscale (1 channel)
    gray_img = img.convert('L')
    
    # Convert PIL image to numpy array
    gray_array = np.array(gray_img, dtype=np.uint8)
    
    # Convert 8-bit to 16-bit using the selected strategy
    if strategy == 'shift':
        # Left-shifting by 8 bits (multiplying by 256)
        # This effectively adds zeros to the 8 LSB bits
        gray_16bit = (gray_array.astype(np.uint16) << 8)
    elif strategy == 'linear':
        # Linear scaling: map [0, 255] to [0, 65535]
        # Multiply by 257 to scale from 8-bit to 16-bit range
        gray_16bit = (gray_array.astype(np.uint16) * 257)
    elif strategy == 'lsb_noise':
        # Linear scaling first: map [0, 255] to [0, 65535]
        gray_16bit = (gray_array.astype(np.uint16) * 257)
        # Generate noise based on pixel values to simulate thermal fluctuations
        # Noise is proportional to the pixel value, scaled by noise_factor
        # Convert to float for calculations
        pixel_values_float = gray_array.astype(np.float32)
        # Generate random noise proportional to pixel values (0-1 range)
        random_noise = np.random.rand(*gray_array.shape).astype(np.float32)
        # Scale noise by pixel value and noise_factor, then map to LSB 8-bit range (0-255)
        noise_factor: float = 16.0
        noise = (pixel_values_float * random_noise * noise_factor).astype(np.uint16)
        # Clamp noise to 8-bit range (0-255)
        noise = np.clip(noise, 0, 255)
        # Mask out the lower 8 bits and replace with noise
        gray_16bit = (gray_16bit & 0xFF00) | noise
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'shift', 'linear', or 'lsb_noise'.")
    
    # Create PIL image from 16-bit array
    output_img = Image.fromarray(gray_16bit, mode='I;16')
    
    # Save as 16-bit grayscale PNG
    output_img.save(output_path, format='PNG')


if __name__ == '__main__':
    # convert_8bit_rgb_to_16bit_grayscale(
    #     output_path="16bit_converted/thermal_085.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/obj_022_01_D3_th.bmp"),
    #     output_path="16bit_converted/obj_022_01_D3_th.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/obj_thermal_088_8bit.png"),
    #     output_path="16bit_converted/obj_thermal_088.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/inf_thermal_002.png"),
    #     output_path="16bit_converted/inf_thermal_002.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_100.png"),
    #     output_path="16bit_converted/thermal_100.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/030_01_D2_th_8bit.bmp"),
    #     output_path="16bit_converted/030_01_D2_th.png",
    #     strategy='lsb_noise',
    # )
    # convert_8bit_rgb_to_16bit_grayscale(
    #     input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_019_8bit.png"),
    #     output_path="16bit_converted/thermal_019.png",
    #     strategy='lsb_noise',
    # )
    convert_8bit_rgb_to_16bit_grayscale(
        input_path=str(PYTHON_PROJECT_DIR / "16bit_converted/thermal_062_8bit.png"),
        output_path="16bit_converted/thermal_062.png",
        strategy='lsb_noise',
    )


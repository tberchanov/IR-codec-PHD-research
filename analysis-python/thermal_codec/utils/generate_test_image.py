#!/usr/bin/env python3
"""
Generate a test PNG image for analysis.

This script creates a 128x128 grayscale 16-bit PNG image where:
- Left half (columns 0-63): black (value 0)
- Right half (columns 64-127): white (value 65535)

The image is useful for testing image processing algorithms and verifying
that they can handle 16-bit grayscale images correctly.
"""

import numpy as np
import imageio.v3 as iio
import matplotlib.pyplot as plt


def generate_test_image(width=128, height=128):
    """
    Generate a test image with left half black and right half white.
    
    Args:
        width (int): Width of the image (default: 128)
        height (int): Height of the image (default: 128)
    
    Returns:
        np.ndarray: 2D array of uint16 values representing the test image
    """
    # Create a 16-bit grayscale image (uint16: 0-65535)
    image = np.zeros((height, width), dtype=np.uint16)
    
    # Calculate the middle point to divide the image
    mid_point = width // 2
    
    # Left half: black (0)
    image[:, :mid_point] = 0
    
    # Right half: white (65535 - maximum value for 16-bit)
    image[:, mid_point:] = 65535
    
    return image


def generate_diagonal_test_image(width=128, height=128):
    """
    Generate a test image with diagonal split between max and min values.
    
    Args:
        width (int): Width of the image (default: 128)
        height (int): Height of the image (default: 128)
    
    Returns:
        np.ndarray: 2D array of uint16 values representing the test image
    """
    # Create a 16-bit grayscale image (uint16: 0-65535)
    image = np.zeros((height, width), dtype=np.uint16)
    
    # Create coordinate grids
    y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    
    # Create diagonal split: pixels above the diagonal get max value, below get min value
    # Diagonal equation: y = x (from top-left to bottom-right)
    # For pixels above diagonal: y < x (max value)
    # For pixels below diagonal: y >= x (min value)
    image[y_coords < x_coords] = 65535  # Above diagonal: white (max)
    image[y_coords >= x_coords] = 0     # Below diagonal: black (min)
    
    return image


def save_test_image(image, output_path="test_image_16bit.png"):
    """
    Save the test image as a 16-bit PNG file.
    
    Args:
        image (np.ndarray): The image array to save
        output_path (str): Path where to save the PNG file
    """
    # Save as 16-bit PNG
    iio.imwrite(output_path, image)
    print(f"Test image saved to: {output_path}")
    
    # Verify the saved image
    saved_image = iio.imread(output_path)
    print(f"Saved image info:")
    print(f"  Shape: {saved_image.shape}")
    print(f"  Data type: {saved_image.dtype}")
    print(f"  Min value: {np.min(saved_image)}")
    print(f"  Max value: {np.max(saved_image)}")


def display_test_image(image, title="Test Image (16-bit)"):
    """
    Display the test image using matplotlib.
    
    Args:
        image (np.ndarray): The image array to display
        title (str): Title for the main image display
    """
    plt.figure(figsize=(10, 8))
    
    # Display the image
    plt.subplot(2, 2, 1)
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show the left half (should be black)
    plt.subplot(2, 2, 2)
    left_half = image[:, :64]
    plt.imshow(left_half, cmap='gray')
    plt.title('Left Half')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show the right half (should be white)
    plt.subplot(2, 2, 3)
    right_half = image[:, 64:]
    plt.imshow(right_half, cmap='gray')
    plt.title('Right Half')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show histogram of pixel values
    plt.subplot(2, 2, 4)
    plt.hist(image.ravel(), bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Pixel Value Distribution')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def display_diagonal_test_image(image):
    """
    Display the diagonal test image using matplotlib.
    
    Args:
        image (np.ndarray): The image array to display
    """
    plt.figure(figsize=(12, 8))
    
    # Display the full image
    plt.subplot(2, 3, 1)
    plt.imshow(image, cmap='gray')
    plt.title('Diagonal Test Image (16-bit)')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show top-left quadrant
    plt.subplot(2, 3, 2)
    top_left = image[:64, :64]
    plt.imshow(top_left, cmap='gray')
    plt.title('Top-Left Quadrant')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show top-right quadrant
    plt.subplot(2, 3, 3)
    top_right = image[:64, 64:]
    plt.imshow(top_right, cmap='gray')
    plt.title('Top-Right Quadrant')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show bottom-left quadrant
    plt.subplot(2, 3, 4)
    bottom_left = image[64:, :64]
    plt.imshow(bottom_left, cmap='gray')
    plt.title('Bottom-Left Quadrant')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show bottom-right quadrant
    plt.subplot(2, 3, 5)
    bottom_right = image[64:, 64:]
    plt.imshow(bottom_right, cmap='gray')
    plt.title('Bottom-Right Quadrant')
    plt.colorbar(label='Pixel Value')
    plt.axis('on')
    
    # Show histogram of pixel values
    plt.subplot(2, 3, 6)
    plt.hist(image.ravel(), bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Pixel Value Distribution')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def main():
    """Main function to generate, save, and display the test images."""
    print("Generating 128x128 16-bit grayscale test images...")
    width = 128
    height = 128
    # Generate the horizontal split test image
    print("\n1. Generating horizontal split test image...")

    test_image = generate_test_image(width, height)
    
    print(f"Horizontal split image generated:")
    print(f"  Shape: {test_image.shape}")
    print(f"  Data type: {test_image.dtype}")
    print(f"  Min value: {np.min(test_image)}")
    print(f"  Max value: {np.max(test_image)}")
    
    # Save the horizontal split image
    save_test_image(test_image, f"test_image_16bit_horizontal_{width}x{height}.png")
    
    # Generate the diagonal split test image
    print("\n2. Generating diagonal split test image...")
    diagonal_width = 8
    diagonal_height = 8
    diagonal_image = generate_diagonal_test_image(diagonal_width, diagonal_height)
    
    print(f"Diagonal split image generated:")
    print(f"  Shape: {diagonal_image.shape}")
    print(f"  Data type: {diagonal_image.dtype}")
    print(f"  Min value: {np.min(diagonal_image)}")
    print(f"  Max value: {np.max(diagonal_image)}")
    
    # Save the diagonal split image
    save_test_image(diagonal_image, f"test_image_16bit_diagonal_{diagonal_width}x{diagonal_height}.png")
    
    # Display both images
    print("\nDisplaying the horizontal split test image...")
    display_test_image(test_image, "Horizontal Split Test Image (16-bit)")
    
    print("\nDisplaying the diagonal split test image...")
    display_diagonal_test_image(diagonal_image)
    
    print("\nTest image generation complete!")


if __name__ == "__main__":
    main()

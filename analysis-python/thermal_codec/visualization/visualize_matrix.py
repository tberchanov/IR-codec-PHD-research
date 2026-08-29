import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union, Tuple


def display_matrix(matrix: np.ndarray, 
                  title: Optional[str] = None,
                  cmap: str = 'gray',
                  aspect: str = 'auto',
                  figsize: Tuple[int, int] = (8, 6),
                  show_colorbar: bool = True,
                  colorbar_label: Optional[str] = None,
                  normalize: bool = False,
                  vmin: Optional[float] = None,
                  vmax: Optional[float] = None,
                  show_ticks: bool = False,
                  show_values: bool = False,
                  value_format: str = '.2f',
                  value_fontsize: int = 8,
                  value_color: str = 'black',
                  save_path: Optional[str] = None,
                  dpi: int = 100) -> None:
    """
    Display a 2D matrix using matplotlib.
    
    Args:
        matrix: 2D numpy array to display
        title: Title for the plot (optional)
        cmap: Colormap for the matrix visualization (default: 'gray')
        aspect: Aspect ratio of the plot ('auto', 'equal', or a number)
        figsize: Figure size as (width, height) tuple
        show_colorbar: Whether to show a colorbar
        colorbar_label: Label for the colorbar (optional)
        normalize: Whether to normalize the matrix to [0, 1] range
        vmin: Minimum value for color scaling (optional)
        vmax: Maximum value for color scaling (optional)
        show_ticks: Whether to show axis ticks
        show_values: Whether to display numerical values in each cell
        value_format: Format string for displaying values (e.g., '.2f', '.1f')
        value_fontsize: Font size for the displayed values
        value_color: Color for the displayed values
        save_path: Path to save the plot (optional)
        dpi: DPI for saving the plot
    """
    # Input validation
    if not isinstance(matrix, np.ndarray):
        raise TypeError("Matrix must be a numpy array")
    
    if matrix.ndim != 2:
        raise ValueError("Matrix must be 2-dimensional")
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize matrix if requested
    display_matrix = matrix.copy()
    if normalize:
        min_val = np.min(matrix)
        max_val = np.max(matrix)
        if max_val > min_val:  # Avoid division by zero
            display_matrix = (matrix - min_val) / (max_val - min_val)
    
    # Display the matrix
    im = ax.imshow(display_matrix, cmap=cmap, aspect=aspect, vmin=vmin, vmax=vmax)
    
    # Set title
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Configure axis
    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Add colorbar if requested
    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if colorbar_label:
            cbar.set_label(colorbar_label, fontsize=12)
    
    # Add text annotations for values if requested
    if show_values:
        # Only show values for reasonably sized matrices to avoid clutter
        if matrix.shape[0] <= 20 and matrix.shape[1] <= 20:
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    value = display_matrix[i, j]
                    text = ax.text(j, i, f'{value:{value_format}}', 
                                 ha='center', va='center', 
                                 fontsize=value_fontsize, color=value_color,
                                 weight='bold')
        else:
            print("Warning: Matrix too large to display values. Use show_values=True only for matrices <= 20x20.")
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    # Show the plot
    plt.show()


def display_matrices_side_by_side(matrices: list, 
                                 titles: Optional[list] = None,
                                 cmaps: Optional[list] = None,
                                 figsize: Tuple[int, int] = (12, 6),
                                 show_colorbars: bool = True,
                                 normalize: bool = False,
                                 show_values: bool = False,
                                 value_format: str = '.2f',
                                 value_fontsize: int = 8,
                                 value_color: str = 'black',
                                 save_path: Optional[str] = None) -> None:
    """
    Display multiple 2D matrices side by side for comparison.
    
    Args:
        matrices: List of 2D numpy arrays to display
        titles: List of titles for each subplot (optional)
        cmaps: List of colormaps for each matrix (optional)
        figsize: Figure size as (width, height) tuple
        show_colorbars: Whether to show colorbars
        normalize: Whether to normalize each matrix to [0, 1] range
        save_path: Path to save the plot (optional)
    """
    if not matrices:
        raise ValueError("Matrices list cannot be empty")
    
    n_matrices = len(matrices)
    
    # Set default values
    if titles is None:
        titles = [f"Matrix {i+1}" for i in range(n_matrices)]
    if cmaps is None:
        cmaps = ['gray'] * n_matrices
    
    # Validate inputs
    if len(titles) != n_matrices:
        raise ValueError("Number of titles must match number of matrices")
    if len(cmaps) != n_matrices:
        raise ValueError("Number of colormaps must match number of matrices")
    
    # Create subplots
    fig, axes = plt.subplots(1, n_matrices, figsize=figsize)
    
    # Handle single matrix case
    if n_matrices == 1:
        axes = [axes]
    
    # Display each matrix
    for i, (matrix, title, cmap) in enumerate(zip(matrices, titles, cmaps)):
        # Input validation
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            raise ValueError(f"Matrix {i+1} must be a 2D numpy array")
        
        # Normalize matrix if requested
        display_matrix = matrix.copy()
        if normalize:
            min_val = np.min(matrix)
            max_val = np.max(matrix)
            if max_val > min_val:
                display_matrix = (matrix - min_val) / (max_val - min_val)
        
        # Display the matrix
        im = axes[i].imshow(display_matrix, cmap=cmap, aspect='auto')
        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        
        # Add colorbar if requested
        if show_colorbars:
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        # Add text annotations for values if requested
        if show_values:
            # Only show values for reasonably sized matrices to avoid clutter
            if matrix.shape[0] <= 20 and matrix.shape[1] <= 20:
                for row in range(matrix.shape[0]):
                    for col in range(matrix.shape[1]):
                        value = display_matrix[row, col]
                        text = axes[i].text(col, row, f'{value:{value_format}}', 
                                         ha='center', va='center', 
                                         fontsize=value_fontsize, color=value_color,
                                         weight='bold')
            else:
                print(f"Warning: Matrix {i+1} too large to display values. Use show_values=True only for matrices <= 20x20.")
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    # Show the plot
    plt.show()


def display_matrix_with_histogram(matrix: np.ndarray,
                                 title: Optional[str] = None,
                                 cmap: str = 'gray',
                                 figsize: Tuple[int, int] = (12, 5),
                                 bins: int = 256,
                                 save_path: Optional[str] = None) -> None:
    """
    Display a 2D matrix alongside its histogram.
    
    Args:
        matrix: 2D numpy array to display
        title: Title for the plot (optional)
        cmap: Colormap for the matrix visualization
        figsize: Figure size as (width, height) tuple
        bins: Number of histogram bins
        save_path: Path to save the plot (optional)
    """
    # Input validation
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("Matrix must be a 2D numpy array")
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Display the matrix
    im1 = ax1.imshow(matrix, cmap=cmap, aspect='auto')
    ax1.set_title('Matrix Visualization' if not title else title, fontsize=14, fontweight='bold')
    ax1.set_xticks([])
    ax1.set_yticks([])
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    # Display histogram
    ax2.hist(matrix.ravel(), bins=bins, fc='k', ec='k', alpha=0.7)
    ax2.set_title('Histogram', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Value')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    # Add statistics text
    # stats_text = f'Min: {np.min(matrix):.2f}\nMax: {np.max(matrix):.2f}\nMean: {np.mean(matrix):.2f}\nStd: {np.std(matrix):.2f}'
    # ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
    #          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    # Show the plot
    plt.show()


# Example usage and testing
if __name__ == "__main__":
    # Create a sample matrix
    sample_matrix = np.random.rand(32, 32)
    
    # Test basic display
    print("Testing basic matrix display...")
    display_matrix(sample_matrix, title="Random Matrix", cmap='viridis')
    
    # Test matrix with values displayed
    print("Testing matrix with values displayed...")
    small_matrix = np.random.rand(8, 8)
    display_matrix(small_matrix, title="Small Matrix with Values", 
                  cmap='viridis', show_values=True, value_format='.3f')
    
    # Test side-by-side display
    print("Testing side-by-side display...")
    matrix1 = np.random.rand(50, 50)
    matrix2 = np.random.rand(50, 50)
    display_matrices_side_by_side([matrix1, matrix2], 
                                 titles=["Matrix 1", "Matrix 2"],
                                 cmaps=['viridis', 'plasma'])
    
    # Test side-by-side with values
    print("Testing side-by-side display with values...")
    small_matrix1 = np.random.rand(6, 6)
    small_matrix2 = np.random.rand(6, 6)
    display_matrices_side_by_side([small_matrix1, small_matrix2], 
                                 titles=["Small Matrix 1", "Small Matrix 2"],
                                 cmaps=['viridis', 'plasma'],
                                 show_values=True, value_format='.2f')
    
    # Test matrix with histogram
    print("Testing matrix with histogram...")
    display_matrix_with_histogram(sample_matrix, title="Sample Matrix with Histogram")

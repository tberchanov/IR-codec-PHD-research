#!/usr/bin/env python3
"""
Simple script to load and visualize a 2D matrix from an NPY file.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from thermal_codec.paths import KOTLIN_DATA_DIR


# Hardcoded default path to the NPY file.
# You can change this to any existing .npy file with a 2D matrix.
NPY_FILE_PATH: str = (
    str(KOTLIN_DATA_DIR / "informativenessMap/obj_thermal_088_obj.npy")
)


def load_matrix(npy_file_path: str) -> np.ndarray:
    """
    Load a 2D matrix from an NPY file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be loaded or does not contain a 2D matrix.
    """
    if not os.path.exists(npy_file_path):
        raise FileNotFoundError(f"File '{npy_file_path}' not found.")

    try:
        matrix = np.load(npy_file_path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Error loading NPY file '{npy_file_path}': {exc}") from exc

    if matrix.ndim < 2:
        raise ValueError(
            f"Expected at least a 2D array, but got {matrix.ndim}D with shape {matrix.shape}"
        )

    # If the array has more than 2 dimensions, take the first 2D slice.
    if matrix.ndim > 2:
        # This will handle common shapes like (N, H, W) by taking the first index along axis 0.
        matrix = matrix[0]

    if matrix.ndim != 2:
        raise ValueError(
            f"Expected a 2D matrix after slicing, but got {matrix.ndim}D with shape {matrix.shape}"
        )

    return matrix


def visualize_matrix(matrix: np.ndarray, title: str | None = None) -> None:
    """
    Visualize a 2D matrix using matplotlib.
    """
    if matrix.ndim != 2:
        raise ValueError(f"visualize_matrix expects a 2D matrix, got shape {matrix.shape}")

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(matrix, cmap="gray", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Value")

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    if title:
        ax.set_title(title)

    fig.tight_layout()
    plt.show()


def resolve_npy_path_from_args(default_path: str) -> str:
    """
    Resolve the NPY file path, optionally overridden by a command-line argument.

    Usage:
        python new_npy_visualizer.py              # uses default_path
        python new_npy_visualizer.py /path/to/file.npy  # uses provided path
    """
    if len(sys.argv) > 1:
        return sys.argv[1]
    return default_path


def main() -> None:
    npy_path = resolve_npy_path_from_args(NPY_FILE_PATH)

    try:
        matrix = load_matrix(npy_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    title = f"Matrix from {os.path.basename(npy_path)}"
    visualize_matrix(matrix, title=title)


if __name__ == "__main__":
    main()


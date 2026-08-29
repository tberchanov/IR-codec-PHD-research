import sys
from pathlib import Path

import numpy as np


# round_by_multiplicity(26, 8)  --> 24
def round_by_multiplicity(number, multiplicity):
    return int(number / multiplicity) * multiplicity


def cut_matrix(matrix, multiplicity):
    shape = matrix.shape
    cut_shape_x = round_by_multiplicity(shape[0], multiplicity)
    cut_shape_y = round_by_multiplicity(shape[1], multiplicity)
    return matrix[0:cut_shape_x, 0:cut_shape_y]


# Transforms 20x20 to 16x16
def example():
    X = np.linspace(1, 20, 20)
    Y = np.linspace(1, 20, 20)
    X, Y = np.meshgrid(X, Y)
    print(X)
    print()
    print(cut_matrix(X, 8))


# Cuts all *.npy files
def cut_file_matrices(inputDir):
    for path in Path(inputDir).iterdir():
        if not path.__str__().endswith(".npy"):
            continue
        matrix = np.load(path)
        print(f"Cutting matrix with shape: {matrix.shape}")
        result = cut_matrix(matrix, 8)
        np.save(path, result)


# Cutting causes DATA LOSSES!!
if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m thermal_codec.data.cut_matrix NPY_DIR")
    cut_file_matrices(sys.argv[1])

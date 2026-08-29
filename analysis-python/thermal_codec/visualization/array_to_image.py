import matplotlib.pyplot as plt
import numpy as np


def create_picture_for_mini_segment(array, name):
    create_picture_for_matrix(array, 4, 4, name)


def create_picture_for_segment(array, name):
    create_picture_for_matrix(array, 8, 8, name)


def create_picture_for_matrix(array, width, height, name):
    # array.astype(np.uint8)
    array.resize((width, height))
    plt.gray()
    plt.imshow(array)
    plt.imsave(name, array)


if __name__ == '__main__':
    create_picture_for_mini_segment(
        np.array([
            1, 1, 1, 1,
            0, 0, 0, 0,
            1, 1, 1, 1,
            0, 0, 0, 0,
        ]),
        "test.jpeg"
    )

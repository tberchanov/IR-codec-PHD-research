import numpy as np
import matplotlib.pyplot as plt


def generate_sample_data():
    np.random.seed(7)

    # --- Left matrix (RMSD-like): 0..~3.8, mostly blue with a warm blob ---
    y, x = np.mgrid[0:16, 0:16]

    # Primary hot spot centred at roughly (7, 8)
    g1 = 3.8 * np.exp(-((y - 7)**2 + (x - 8)**2) / (2 * 2.5**2))
    # Secondary warm area around (5, 4)
    g2 = 2.0 * np.exp(-((y - 5.5)**2 + (x - 4)**2) / (2 * 2.0**2))
    # Cool gradient pulling bottom-left toward 0
    gradient = 0.6 * (1.0 - y / 15.0) + 0.4 * (1.0 - x / 15.0)

    left = g1 + g2 + 0.5 * gradient + np.random.uniform(-0.25, 0.25, (16, 16))
    left = np.clip(left, 0.0, 3.8)

    # --- Right matrix (entropy-like): ~5.2..5.9, mostly red with scattered cool spots ---
    right = np.random.uniform(5.55, 5.80, (16, 16))

    # Scattered cool cells (blue patches visible in the image)
    cool_positions = [
        (1, 14), (2, 5), (3, 13), (5, 10), (6, 13), (6, 14),
        (8, 12), (8, 13), (10, 5), (10, 11), (10, 12),
        (12, 6), (13, 5), (13, 7), (14, 7), (14, 8),
    ]
    for r, c in cool_positions:
        right[r, c] = np.random.uniform(5.20, 5.35)

    # A few very dark red cells
    hot_positions = [
        (0, 7), (2, 10), (5, 2), (5, 6), (6, 3), (7, 0),
        (8, 4), (10, 14), (13, 12), (14, 3),
    ]
    for r, c in hot_positions:
        right[r, c] = np.random.uniform(5.85, 5.92)

    right = np.clip(right, 5.20, 5.92)

    return left, right


def plot_dual_heatmap(left_matrix, right_matrix, left_title=None, right_title=None):
    tick_fs = 15       # default 10 * 1.3
    title_fs = 17.6    # default 12 * 1.3
    cbar_fs = 15       # default 10 * 1.3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    im1 = ax1.imshow(left_matrix, cmap='coolwarm', interpolation='nearest')
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(labelsize=cbar_fs)
    ax1.set_xticks(range(0, left_matrix.shape[1], 2))
    ax1.set_yticks(range(0, left_matrix.shape[0], 2))
    ax1.tick_params(labelsize=tick_fs)
    if left_title:
        ax1.set_title(left_title, fontsize=title_fs)

    im2 = ax2.imshow(right_matrix, cmap='coolwarm', interpolation='nearest')
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=cbar_fs)
    ax2.set_xticks(range(0, right_matrix.shape[1], 2))
    ax2.set_yticks(range(0, right_matrix.shape[0], 2))
    ax2.tick_params(labelsize=tick_fs)
    if right_title:
        ax2.set_title(right_title, fontsize=title_fs)

    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    left, right = generate_sample_data()
    plot_dual_heatmap(left, right)

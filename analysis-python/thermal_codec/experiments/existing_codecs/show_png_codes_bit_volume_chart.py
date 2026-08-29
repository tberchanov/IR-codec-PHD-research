import matplotlib.pyplot as plt
import numpy as np

FONT_SCALE = 1.4
plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"] * FONT_SCALE})


def load_bit_volume_series():
    images = [f"Img{i}" for i in range(1, 11)]
    png_bits = [
        350_000,
        400_000,
        50_000,
        60_000,
        30_000,
        25_000,
        35_000,
        50_000,
        70_000,
        75_000,
    ]
    codes_bits = [
        250_000,
        270_000,
        15_000,
        20_000,
        10_000,
        5_000,
        8_000,
        15_000,
        20_000,
        25_000,
    ]
    return images, png_bits, codes_bits


def plot_chart(images, png_bits, codes_bits):
    indices = np.arange(len(images))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(indices - width / 2, png_bits, width, label="PNG")
    ax.bar(indices + width / 2, codes_bits, width, label="Codes")

    ylabel = ax.set_ylabel("Bit volume", fontweight="bold")
    xlabel = ax.set_xlabel("Images", fontweight="bold")
    ax.set_xticks(indices)
    ax.set_xticklabels(images)
    legend = ax.legend(title="Format")
    ax.set_ylim(0, max(png_bits + codes_bits) * 1.05)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_chart(*load_bit_volume_series())


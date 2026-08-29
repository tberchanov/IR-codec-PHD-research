import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_series(csv_path: Path):
    images = []
    sgc = []
    emc = []
    psnr_labels = []

    with csv_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            images.append(row["Image Category"])
            sgc.append(float(row["SGC CC"]))
            emc.append(float(row["EMC CC"]))
            psnr_labels.append(row["PSNR"])

    return images, sgc, emc, psnr_labels


def plot_chart(images, sgc, emc, psnr_labels):
    x = range(len(images))
    offset = 0.18
    label_scale = 1.4

    fig, ax = plt.subplots(figsize=(8, 5))

    bars_sgc = ax.bar(
        [pos - offset for pos in x],
        sgc,
        width=0.36,
        label="SGC",
        color="#1f77b4",
    )
    ax.bar(
        [pos + offset for pos in x],
        emc,
        width=0.36,
        label="EMC",
        color="#ff7f0e",
    )

    for rect, label in zip(bars_sgc, psnr_labels):
        height = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            height + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=9 * label_scale,
            fontweight="bold",
        )

    ylabel = ax.set_ylabel("Compression coefficients", fontweight="bold")
    xlabel = ax.set_xlabel("Images", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(images)
    ax.set_ylim(0, 3)
    legend = ax.legend(title="Methods")

    for text in (xlabel, ylabel):
        text.set_fontsize(text.get_fontsize() * label_scale)

    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontsize(tick.get_fontsize() * label_scale)

    legend.get_title().set_fontsize(legend.get_title().get_fontsize() * label_scale)
    for text in legend.get_texts():
        text.set_fontsize(text.get_fontsize() * label_scale)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    csv_file = Path(__file__).parent / "SGC_vs_EMC.csv"
    plot_chart(*load_series(csv_file))


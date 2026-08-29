import matplotlib.pyplot as plt

FONT_SCALE = 1.4
plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"] * FONT_SCALE})


def plot_a11_distribution():
    categories = [
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "H6",
        "H7",
        "H8",
        "H9",
        "H10",
        "H11",
        "H12",
        "H13",
        "H14",
        "H15",
        "L16",
    ]
    frequencies = [
        0.5,
        1.4,
        1.8,
        1.5,
        3.3,
        2.6,
        3.5,
        1.8,
        0.6,
        1.2,
        0.0,
        2.4,
        2.0,
        2.6,
        3.0,
        6.0,
    ]

    colors = ["#0b7d22"] * (len(categories) - 1) + ["#800080"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(categories, frequencies, color=colors)

    ax.set_title("A11")
    ax.set_xlabel("Values")
    ax.set_ylabel("Frequencies")
    ax.set_ylim(0, 6.5)
    ax.set_yticks(range(0, 7))
    plt.setp(ax.get_xticklabels(), rotation=90)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_a11_distribution()


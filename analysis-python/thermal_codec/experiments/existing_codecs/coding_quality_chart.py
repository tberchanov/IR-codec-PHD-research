import numpy as np
import matplotlib.pyplot as plt

def show_16b_chart():
    # Example data
    images = ['Img1_16', 'Img2_16', 'Img3_16', 'Img4_16', 'Img5_16']
    # “Compression coefficients” (the bar heights)
    sgc_vals = [1.6, 1.9, 1.8, 1.9, 2.8]
    emc_vals = [1.2, 1.4, 1.3, 1.4, 2.0]
    # dB values to annotate above the SGC (green) bars
    sgc_db = [99.27, 100.06, 99.83, 99.89, 99.97]

    x = np.arange(len(images))  # the label locations
    width = 0.35                # the width of the bars

    fig, ax = plt.subplots(figsize=(7,5))

    # Plot the bars
    bars_sgc = ax.bar(x - width/2, sgc_vals, width, label='SGC')
    bars_emc = ax.bar(x + width/2, emc_vals, width, label='EMC')

    # Add labels above the green (SGC) bars for the dB values
    for bar, dB in zip(bars_sgc, sgc_db):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2,   # x-position (center of the bar)
            height,                           # y-position (top of the bar)
            f'{dB} dB',
            ha='center', va='bottom',
            fontsize=9,
        )

    # Set axis labels, ticks, and title
    ax.set_ylabel('Compression coefficients', fontweight='bold', fontsize=12)
    ax.set_xlabel('Images', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(images)
    ax.set_ylim([0, 3])  # adjust if needed
    ax.legend(title='Methods')

    plt.tight_layout()
    plt.show()


def show_OTIS_chart():
    # Example data
    images = [f'Img{i}' for i in range(1, 11)]  # Img1 through Img10
    png_vals = [350000, 400000, 50000, 60000, 30000, 25000, 35000, 50000, 70000, 75000]
    codes_vals = [250000, 270000, 15000, 20000, 10000, 5000, 8000, 15000, 20000, 25000]

    x = np.arange(len(images))  # the label locations
    width = 0.35  # the width of the bars

    fig, ax = plt.subplots(figsize=(7, 5))

    # Plot the bars side by side
    bars_png = ax.bar(x - width / 2, png_vals, width, label='PNG')
    bars_codes = ax.bar(x + width / 2, codes_vals, width, label='Codes')

    # Add titles and labels
    ax.set_ylabel('Bit volume', fontweight='bold', fontsize=12)
    ax.set_xlabel('Images', fontweight='bold', fontsize=12)
    # ax.set_title('Bit volume comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(images)
    ax.legend(title='Format')

    # Adjust the y‐axis limit to show all bars clearly (optional)
    max_val = max(png_vals + codes_vals)
    ax.set_ylim([0, max_val * 1.1])

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # show_16b_chart()
    show_OTIS_chart()
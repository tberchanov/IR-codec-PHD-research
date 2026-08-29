import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from thermal_codec.paths import KOTLIN_DATA_DIR


def plot_compression_rate_chart(csv_path: str = None):
    """
    Display a filled line chart for compressionRate from ablation_results_averaged.csv
    
    Args:
        csv_path: Path to the ablation_results_averaged.csv file.
                  If None, uses the default path in the ablation folder.
    """
    if csv_path is None:
        csv_path = str(KOTLIN_DATA_DIR / "ablation/ablation_results_averaged.csv")
    
    # Read the CSV file
    df = pd.read_csv(csv_path)
    
    # Filter out rows with empty compressionRate values
    df_filtered = df[df['compressionRate'].notna() & (df['compressionRate'] != '')].copy()
    
    # Convert compressionRate to float
    df_filtered['compressionRate'] = df_filtered['compressionRate'].astype(float)
    
    # Get tags and compression rates
    tags = df_filtered['tag'].values
    compression_rates = df_filtered['compressionRate'].values
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create filled line chart (area chart)
    ax.fill_between(
        range(len(tags)),
        compression_rates,
        alpha=0.5,
        color='#1f77b4',
        label='Compression Rate'
    )
    
    # Add line on top
    ax.plot(
        range(len(tags)),
        compression_rates,
        marker='o',
        markersize=8,
        linewidth=2,
        color='#1f77b4',
        label='Compression Rate'
    )
    
    # Customize the plot
    ax.set_xlabel('Experiment Tag', fontsize=18.7, fontweight='bold')
    ax.set_ylabel('Compression Rate', fontsize=18.7, fontweight='bold')
    ax.set_title('Compression Rate Across Ablation Experiments', fontsize=21.8, fontweight='bold')
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(tags, rotation=45, ha='right', fontsize=18.7)
    ax.tick_params(axis='y', labelsize=18.7)
    ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.6)
    
    # Add value labels on points
    for i, (tag, rate) in enumerate(zip(tags, compression_rates)):
        ax.text(
            i,
            rate + max(compression_rates) * 0.02,  # Slight offset above the point
            f'{rate:.3f}',
            ha='center',
            va='bottom',
            fontsize=14.0,
            fontweight='bold'
        )
    
    # Set y-axis to start from 0 with some padding
    y_max = max(compression_rates)
    ax.set_ylim(0, y_max * 1.15)
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    plot_compression_rate_chart()


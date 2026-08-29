import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from thermal_codec.analysis.rmsd_analysis import calculate_rmsd, load_image_or_npy

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'inpainting_quality_improve_experiment')

ORIGINAL_PATH = os.path.join(BASE_DIR, 'sample9.2739.png')
QUANTIZED_PATH = os.path.join(BASE_DIR, 'quantized.png')
INPAINTED_PATH = os.path.join(BASE_DIR, 'inpainted.png')

SEGMENT_SIZE = 4


def run_experiment():
    original = load_image_or_npy(ORIGINAL_PATH)
    quantized = load_image_or_npy(QUANTIZED_PATH)
    inpainted = load_image_or_npy(INPAINTED_PATH)

    print(f"Original  shape: {original.shape}, dtype: {original.dtype}")
    print(f"Quantized shape: {quantized.shape}, dtype: {quantized.dtype}")
    print(f"Inpainted shape: {inpainted.shape}, dtype: {inpainted.dtype}")

    rmsd_q_overall, rmsd_q_blocks = calculate_rmsd(original, quantized, segment_size=SEGMENT_SIZE)
    rmsd_i_overall, rmsd_i_blocks = calculate_rmsd(original, inpainted, segment_size=SEGMENT_SIZE)

    print(f"\nOverall RMSD (quantized  vs original): {rmsd_q_overall:.4f}")
    print(f"Overall RMSD (inpainted  vs original): {rmsd_i_overall:.4f}")

    diff_map = rmsd_i_blocks - rmsd_q_blocks
    improved_mask = (rmsd_i_blocks < rmsd_q_blocks).astype(float)

    valid = ~np.isnan(rmsd_q_blocks) & ~np.isnan(rmsd_i_blocks)
    total_blocks = int(np.sum(valid))
    improved_count = int(np.sum(improved_mask[valid]))
    worsened_count = int(np.sum((rmsd_i_blocks > rmsd_q_blocks)[valid]))
    equal_count = total_blocks - improved_count - worsened_count

    print(f"\n{'='*50}")
    print(f"Block-wise comparison ({SEGMENT_SIZE}x{SEGMENT_SIZE} segments)")
    print(f"{'='*50}")
    print(f"Total valid blocks : {total_blocks}")
    print(f"Improved (inpainted better) : {improved_count}  ({100*improved_count/total_blocks:.1f}%)")
    print(f"Worsened (quantized better) : {worsened_count}  ({100*worsened_count/total_blocks:.1f}%)")
    print(f"Equal                       : {equal_count}  ({100*equal_count/total_blocks:.1f}%)")

    improved_diffs = diff_map[valid & (diff_map > 0)]
    worsened_diffs = -diff_map[valid & (diff_map < 0)]

    if improved_diffs.size > 0:
        print(f"\nWhere inpainting improved:")
        print(f"  Mean RMSD reduction : {np.mean(improved_diffs):.4f}")
        print(f"  Max  RMSD reduction : {np.max(improved_diffs):.4f}")

    if worsened_diffs.size > 0:
        print(f"\nWhere inpainting worsened:")
        print(f"  Mean RMSD increase  : {np.mean(worsened_diffs):.4f}")
        print(f"  Max  RMSD increase  : {np.max(worsened_diffs):.4f}")

    rwg_cmap = mcolors.LinearSegmentedColormap.from_list(
        'RdWtGn', [(0, 0.6, 0), (1, 1, 1), (1, 0, 0)])

    vmax_abs = max(abs(np.nanmin(diff_map)), abs(np.nanmax(diff_map)))
    diff_norm = mcolors.TwoSlopeNorm(vmin=-vmax_abs, vcenter=0, vmax=vmax_abs)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    panels = [
        (rmsd_q_blocks, 'RMSD: quantized vs original', 'inferno', None),
        (rmsd_i_blocks, 'RMSD: inpainted vs original', 'inferno', None),
        (diff_map, 'Difference (green = improved, red = worsened)', rwg_cmap, diff_norm),
    ]

    for ax, (data, title, cmap, norm) in zip(axes, panels):
        im = ax.imshow(data, cmap=cmap, aspect='auto', norm=norm)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path = os.path.join(BASE_DIR, 'rmsd_comparison.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    FONT_SCALE = 1.8
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"] * FONT_SCALE})
    run_experiment()

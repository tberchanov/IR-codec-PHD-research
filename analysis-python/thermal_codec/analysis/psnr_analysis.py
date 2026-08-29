import numpy as np


BIT_DEPTH = 16
MAX_VAL = float((1 << BIT_DEPTH) - 1)  # 65535 for 16-bit


def rmsd_to_psnr(rmsd: float, bit_depth: int = BIT_DEPTH) -> float:
    """
    Convert RMSD to PSNR (dB) for a given bit depth.

    PSNR = 20 * log10(MAX / RMSD), where MAX = 2^bit_depth - 1.
    Returns inf when RMSD is 0 (identical images).
    """
    if rmsd <= 0.0:
        return float("inf")
    max_val = float((1 << bit_depth) - 1)
    return 20.0 * np.log10(max_val / rmsd)


if __name__ == "__main__":
    compression_data = {
        "Custom codec NoInf": {"rmsd": 783.41},
        "Custom codec Inf": {"rmsd": 3740.79},
        "Custom codec Obj": {"rmsd": 0},
        "JP2 NoInf":          {"rmsd": 995.53},
        "JP2 Inf":          {"rmsd": 2654.95},
        "JP2 Obj":          {"rmsd": 2992.71},
        "HEVC NoInf":         {"rmsd": 986.99},
        "HEVC Inf":         {"rmsd": 2570.54},
        "HEVC Obj":         {"rmsd": 3279.17},
    }

    print(f"PSNR analysis for {BIT_DEPTH}-bit images (MAX = {MAX_VAL:.0f})")
    print(f"{'=' * 70}")
    print(f"{'Codec':<20s}  {'RMSD':>10s}  {'PSNR (dB)':>10s}")
    print(f"{'-' * 70}")

    for label, data in compression_data.items():
        rmsd = data["rmsd"]
        psnr = rmsd_to_psnr(rmsd)
        print(f"{label:<20s}  {rmsd:>10.2f}  {psnr:>10.4f}")

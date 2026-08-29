#!/usr/bin/env python3
"""Display a bar chart of IR camera bitrates (Mbit/s)."""

import matplotlib.pyplot as plt
import numpy as np

# Increase all font sizes by 40% (default base is 10)
scale = 1.4
plt.rcParams.update({
    "font.size": round(10 * scale),
    "axes.titlesize": round(12 * scale),
    "axes.labelsize": round(11 * scale),
    "xtick.labelsize": round(10 * scale),
    "ytick.labelsize": round(10 * scale),
})

CAMERAS = [
    "FLIR A655sc",
    "FLIR 715CTZ",
    "InfraTec VarioCAM HD Z",
    "Teledyne FLIR Neutrino SX12 ISR1200",
]
BITRATES = [24.576, 137.626, 377.487, 1258.291]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(CAMERAS))
bars = ax.bar(
    x,
    BITRATES,
    color=["#2e86ab", "#a23b72", "#f18f01", "#2ecc71"],
    edgecolor="white",
    linewidth=1.2,
)

# Smooth polynomial approximation (passes through all points)
coeffs = np.polyfit(x, BITRATES, 5)
x_fit = np.linspace(x.min(), x.max(), 200)
y_fit = np.polyval(coeffs, x_fit)
ax.plot(
    x_fit,
    y_fit,
    linestyle="-",
    color="#FF0000",  # coral-like, noticeable
    linewidth=3,
)

ax.set_xticks(x)
ax.set_xticklabels(CAMERAS, rotation=15, ha="right")
ax.set_ylabel("Бітрейт (Мбіт/с)")
ax.set_title("")

for bar, val in zip(bars, BITRATES):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, f"{val:.1f}", ha="center", va="bottom", fontsize=round(10 * scale))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

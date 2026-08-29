"""Visualize SSIM values for different encoding methods as a bar chart."""

import matplotlib.pyplot as plt
import numpy as np

# SSIM values for 3 encoding methods
methods = ["Розроблений метод", "JPEG 2000", "HEVC"]
values = [0.884365, 0.870323, 0.869336]
colors = ["#2ecc71", "#3498db", "#e74c3c"]

# Increase all label font sizes by 30%
font_scale = 1.6
plt.rcParams.update({
    "font.size": round(10 * font_scale),
    "axes.titlesize": round(12 * font_scale),
    "axes.labelsize": round(11 * font_scale),
    "xtick.labelsize": round(10 * font_scale),
    "ytick.labelsize": round(10 * font_scale),
})

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(methods))
bars = ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.5)

ax.set_xlabel("")
ax.set_ylabel("SSIM")
ax.set_title("")
ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()

"""Visualize bitrate vs resolution for 3 codecs x 3 content types."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

resolution_labels = ["720x480", "1280x720", "1920x1080"]
resolutions = np.arange(len(resolution_labels))

methods = ["Розроблений метод", "JPEG 2000", "HEVC"]
content_types = ["Малоінформативне", "Інформативне", "Об'єктно-інформативне"]

bitrates = {
    "Розроблений метод": {
        "Малоінформативне":       [9.9,  25.74, 59.4],
        "Інформативне":           [15.3, 39.78, 91.8],
        "Об'єктно-інформативне":  [16.4, 42.38, 98.4],
    },
    "JPEG 2000": {
        "Малоінформативне":       [10.7, 28.5,  64.2],
        "Інформативне":           [16.8, 44.8, 100.8],
        "Об'єктно-інформативне":  [17.5, 46.6, 104.9],
    },
    "HEVC": {
        "Малоінформативне":       [13.2, 35.1,  79.2],
        "Інформативне":           [17.9, 47.6, 107.4],
        "Об'єктно-інформативне":  [18.2, 48.4, 109.2],
    },
}

line_colors = {
    ("Розроблений метод", "Малоінформативне"):      "#d62728",
    ("Розроблений метод", "Інформативне"):          "#2ca02c",
    ("Розроблений метод", "Об'єктно-інформативне"): "#1f77b4",
    ("JPEG 2000", "Малоінформативне"):              "#ff7f0e",
    ("JPEG 2000", "Інформативне"):                  "#9467bd",
    ("JPEG 2000", "Об'єктно-інформативне"):         "#17becf",
    ("HEVC", "Малоінформативне"):                   "#8c564b",
    ("HEVC", "Інформативне"):                       "#e377c2",
    ("HEVC", "Об'єктно-інформативне"):              "#222222",
}


base_font = round(10 * 1.5)
large_font = round(base_font * 1.3)
plt.rcParams.update({
    "font.size":        large_font,
    "axes.titlesize":   large_font,
    "axes.labelsize":   large_font,
    "xtick.labelsize":  large_font,
    "ytick.labelsize":  large_font,
    "legend.fontsize":  base_font,
})

fig, ax = plt.subplots(figsize=(12, 7))

x_smooth = np.linspace(resolutions[0], resolutions[-1], 200)

for method in methods:
    for ctype in content_types:
        y = np.array(bitrates[method][ctype])
        spline = make_interp_spline(resolutions, y, k=2)
        ax.plot(
            x_smooth,
            spline(x_smooth),
            color=line_colors[(method, ctype)],
            linestyle="-",
            linewidth=2,
            label=f"{method} — {ctype}",
        )
        ax.plot(
            resolutions,
            y,
            color=line_colors[(method, ctype)],
            marker="o",
            markersize=5,
            linestyle="none",
        )

ax.set_xticks(resolutions)
ax.set_xticklabels(resolution_labels)
ax.set_xlabel("Роздільна здатність")
ax.set_ylabel("Бітрейт (Мбіт/с)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")

plt.tight_layout()
plt.show()

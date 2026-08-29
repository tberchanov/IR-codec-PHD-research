#!/usr/bin/env python3
"""Display a bar chart with H1-H15 and L16 categories."""

import matplotlib.pyplot as plt
import numpy as np

# Increase all font sizes by 60% (default base is 10)
scale = 2.4
plt.rcParams.update({
    "font.size": round(10 * scale),
    "axes.titlesize": round(12 * scale),
    "axes.labelsize": round(11 * scale),
    "xtick.labelsize": round(10 * scale),
    "ytick.labelsize": round(10 * scale),
})

# Data
labels = ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8', 'H9', 
          'H10', 'H11', 'H12', 'H13', 'H14', 'H15', 'L16']

# values = [0.3, 1.4, 1.7, 1.5, 3.2, 2.5, 3.5, 1.5, 0.5, 1.0, 2.5, 0.0, 2.0, 2.5, 0.5, 5.8]
# values = [0.25, 1.25, 1.35, 3.0, 4.0, 5.5, 1.2, 1.5, 0.5, 1.05, 3.0, 2.0, 3.0, 0.1, 1.5, 8.5]
# values = [0.4, 1.4, 1.2, 4.0, 2.9, 2.7, 1.5, 1.0, 2.0, 0.5, 1.5, 1.8, 2.0, 2.3, 0.5, 8.0]
values = [0.3, 1.0, 1.6, 2.2, 4.7, 6.2, 2.0, 2.0, 0.5, 1.0, 2.5, 1.5, 3.0, 0.5, 1.5, 10.5]

# Colors: blue for H1 to H15, red for L16
colors = ['#4C99D8'] * 15 + ['#E74C3C']

# Create figure and axis
fig, ax = plt.subplots(figsize=(12, 6))

# Create bars
x = np.arange(len(labels))
bars = ax.bar(x, values, color=colors, edgecolor='white', linewidth=0.5)

# Configure axes
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=90, ha='center')
ax.set_ylim(0, 11)
ax.set_yticks(range(0, 12, 2))  # 0, 2, 4, 6, 8, 10

# Add grid
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

# Remove top and right spines for cleaner look
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# White background
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.show()

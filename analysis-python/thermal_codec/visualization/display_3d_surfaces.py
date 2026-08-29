import numpy as np
import matplotlib.pyplot as plt

# Create a figure and 3D axis
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# X: FPS
fps = np.array([30, 45, 60, 75, 90], dtype=float)

# Y: pixel quantity from specific resolutions
resolutions = [
    (128, 128),
    (640, 480),
    # (640, 512),
    (1024, 768),
    (1280, 1024),
    (1920, 1080)
]
widths = np.array([w for w, h in resolutions])
heights = np.array([h for w, h in resolutions])
pixels = (widths * heights).astype(float)

X, Y = np.meshgrid(fps, pixels)

# Z: bitrate = fps * pixels * 16 (bits per frame) -> Mbit/s
Compression_coefficient = 7.8
Z = (X * Y * 16.0) / 1e6 / Compression_coefficient

# Plot the surface with standard colormap
surface = ax.plot_surface(
    X,
    Y,
    Z,
    cmap='viridis',
    edgecolor='none',
    antialiased=True,
)

# Set labels and title with 30% larger font size
font_size_multiplier = 1.3
ax.set_xlabel('FPS', fontsize=10*font_size_multiplier, weight='bold')
# ax.set_ylabel('Pixels (W×H)')
ax.set_zlabel('Бітрейт (Мбіт/с)', fontsize=10*font_size_multiplier, weight='bold')
# Rotate z-axis label to read from bottom to top
ax.zaxis.label.set_rotation(90)
ax.zaxis.label.set_rotation_mode('anchor')
ax.set_title('Bitrate vs FPS and Resolution', fontsize=12*font_size_multiplier)

ax.set_xticks(fps)
ax.set_yticks(pixels)
ax.set_yticklabels([f"{w}×{h}" for w, h in zip(widths, heights)])
for t in ax.get_xticklabels():
    t.set_fontsize(10*font_size_multiplier)
for t in ax.get_yticklabels():
    t.set_rotation(30)
    t.set_horizontalalignment('right')
    t.set_fontsize(10*font_size_multiplier)
for t in ax.get_zticklabels():
    t.set_fontsize(10*font_size_multiplier)

ax.view_init(elev=25, azim=-135)

# Add colorbar to show the mapping
cbar = fig.colorbar(surface, ax=ax, shrink=0.5, aspect=5)
cbar.ax.tick_params(labelsize=10*font_size_multiplier)
cbar.set_label('Bitrate (Mbit/s)', fontsize=10*font_size_multiplier)

# Show the plot
plt.tight_layout()
plt.show()

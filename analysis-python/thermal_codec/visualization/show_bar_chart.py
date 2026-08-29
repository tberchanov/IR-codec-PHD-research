import matplotlib.pyplot as plt
import numpy as np

# Sample data (replace these with your actual data)
image_names = ['Img1', 'Img2', 'Img3', 'Img4']
compression_ratio_1 = [2.27, 4.9, 12.28, 6.81]  # Adaptive
compression_ratio_2 = [2.22, 4.14, 6.57, 2.8]  # Non Adaptive

# Set position of bar on X axis
x = np.arange(len(image_names))
width = 0.35  # width of the bars

# Custom colors
color1 = '#1f77b4'
color2 = '#ff6f61'

font_size = 13

# Create bar chart
fig, ax = plt.subplots()
bars1 = ax.bar(x - width/2, compression_ratio_1, width, label='SOC', color=color1)
bars2 = ax.bar(x + width/2, compression_ratio_2, width, label='SGC', color=color2)

# Labels and titles
ax.set_xlabel('Images', fontsize=font_size)
ax.set_ylabel('Compression coefficient', fontsize=font_size)
ax.set_title('Comparison of Compression Ratios per Image', fontsize=font_size)
ax.set_xticks(x)
ax.set_xticklabels(image_names, fontsize=font_size)
ax.tick_params(axis='y', labelsize=12)
ax.legend(fontsize=font_size)

# Show plot
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# set width of bar
barWidth = 0.25
fig = plt.subplots(figsize=(12, 8))

# set height of bar
PNG = [
    353224,
    415656,
    58848,
    61784,
    56872,
    60704,
    63032,
    70336,
    97952,
    108952,
    121224,
    147232,
    # 172856,
    # 195888,
    # 74224,
    # 86448,
]
ECE = [
    221110,
    246969,
    35100,
    37018,
    34708,
    36785,
    38864,
    43074,
    66165,
    69111,
    80590,
    93898,
    # 113650,
    # 124159,
    # 48622,
    # 53723,
]

# Set position of bar on X axis
br1 = np.arange(len(PNG))
br2 = [x + barWidth for x in br1]
br3 = [x + barWidth for x in br2]

# Make the plot
plt.bar(br1, PNG, color='r', width=barWidth,
        edgecolor='grey', label='PNG')
plt.bar(br2, ECE, color='g', width=barWidth,
        edgecolor='grey', label='Коди')

# Adding Xticks
plt.xlabel('Зображення', fontweight='bold', fontsize=15)
plt.ylabel('Кількість біт', fontweight='bold', fontsize=15)
plt.xticks([r + barWidth for r in range(len(PNG))],
           [
               "Pattern1",
               "Pattern2",
               "Pattern3",
               "Pattern4",
               "Pattern5",
               "Pattern6",
               "Pattern7",
               "Pattern8",
               "Pattern9",
               "Pattern10",
               "Pattern11",
               "Pattern12",
               # "Pattern13",
               # "Pattern14",
               # "Pattern15",
               # "Pattern16",
           ])


def calculate_average_compression_improvement():
    PNG = np.array([
        353224,
        415656,
        58848,
        61784,
        56872,
        60704,
        63032,
        70336,
        97952,
        108952,
        121224,
        147232,
        172856,
        195888,
        74224,
        86448,
    ])
    ECE = np.array([
        221110,
        246969,
        35100,
        37018,
        34708,
        36785,
        38864,
        43074,
        66165,
        69111,
        80590,
        93898,
        113650,
        124159,
        48622,
        53723,
    ])

    sum = 0
    for idx, valuePNG in enumerate(PNG):
        sum += 1 - ECE[idx] / valuePNG
    print(f"Avg: {sum / PNG.size}")


if __name__ == '__main__':
    plt.legend()
    plt.show()

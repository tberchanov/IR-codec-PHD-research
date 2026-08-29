import matplotlib.pyplot as plt

# Дані з таблиці користувача
fps_values = [30, 60, 90]

# Значення бітрейту (Мбіт/с) для кожного кодека при відповідних FPS
bitrate_jpeg2000 = [1.14, 2.28, 3.42]
bitrate_jpegxr = [1.01, 2.02, 3.03]
bitrate_hevc = [1.48, 2.97, 4.45]

# Створення графіку
plt.figure(figsize=(10, 6)) # Задаємо розмір фігури

# Побудова ліній для кожного кодека
# JPEG 2000: синя лінія з круглими маркерами
plt.plot(fps_values, bitrate_jpeg2000, label='JPEG 2000 (K=6.9)', marker='o', linestyle='--', linewidth=2, color='blue')

# JPEG XR: зелена пунктирна лінія з квадратними маркерами
plt.plot(fps_values, bitrate_jpegxr, label='JPEG XR (K=7.8)', marker='s', linestyle='--', linewidth=2, color='green')

# HEVC: червона штрих-пунктирна лінія з трикутними маркерами
plt.plot(fps_values, bitrate_hevc, label='HEVC (K=5.3)', marker='^', linestyle='--', linewidth=2, color='red')

# Додавання заголовку та підписів осей українською мовою
plt.title('Залежність бітової швидкості від частоти кадрів', fontsize=18, pad=20)
plt.xlabel('Частота кадрів (FPS)', fontsize=16)
plt.ylabel('Бітова швидкість (Мбіт/с)', fontsize=16)

# Налаштування вісі X, щоб відображались тільки задані значення FPS
plt.xticks(fps_values, fontsize=16)
plt.yticks(fontsize=16)

# Додавання сітки для кращого сприйняття
plt.grid(True, linestyle='--', alpha=0.7)

# Додавання легенди
plt.legend(fontsize=16)

# Оптимізація розташування елементів
plt.tight_layout()

# Збереження графіку у файл високої якості (опціонально)
# plt.savefig('bitrate_vs_fps_chart.png', dpi=300)

# Відображення графіку
plt.show()
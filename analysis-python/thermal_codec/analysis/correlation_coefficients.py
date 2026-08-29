import numpy as np


def diagonal_correlation_coefficient(matrix):
    """
    Обчислює коефіцієнт кореляції Пірсона між
    сусідніми пікселями по діагоналі (вниз-вправо) в 2D матриці.

    Параметри:
    ----------
    matrix : np.ndarray
        Двовимірний масив розміром N x M (наприклад, 8 x 8).

    Повертає:
    ----------
    float
        Значення коефіцієнта кореляції в діапазоні [-1, 1].
    """

    # Перетворюємо matrix у numpy-масив (якщо він іще не numpy)
    matrix = np.asarray(matrix)
    N, M = matrix.shape

    # Списки для всіх пар (x_k, y_k)
    x_values = []
    y_values = []

    # Збираємо всі діагональні пари "вниз-вправо"
    # для i від 0 до N-2 і j від 0 до M-2
    # Пара (f(i, j), f(i+1, j+1))
    for i in range(N - 1):
        for j in range(M - 1):
            x_values.append(matrix[i, j])
            y_values.append(matrix[i + 1, j + 1])

    # Якщо в матриці лише 1 рядок або 1 стовпець, може не бути жодної діагональної пари
    if len(x_values) == 0:
        # Повертаємо None або 0.0, або можна викинути виняток
        return None

    # Конвертуємо списки в numpy-масиви
    x_values = np.array(x_values)
    y_values = np.array(y_values)

    # Використовуємо np.corrcoef для обчислення кореляції
    corr_matrix = np.corrcoef(x_values, y_values)

    # Витягуємо кореляцію між x і y (елемент [0,1])
    r_xy = corr_matrix[0, 1]

    return r_xy


def vertical_correlation_coefficient(matrix):
    """
    Обчислює коефіцієнт кореляції Пірсона між
    сусідніми вертикальними пікселями в 2D матриці.

    Параметри:
    ----------
    matrix : np.ndarray
        Двовимірний масив розміром N x M (наприклад, 8 x 8).

    Повертає:
    ----------
    float
        Значення коефіцієнта кореляції в діапазоні [-1, 1].
    """

    # Перетворюємо matrix у numpy-масив (якщо він іще не numpy)
    matrix = np.asarray(matrix)
    N, M = matrix.shape

    # Списки для всіх пар (x_k, y_k)
    x_values = []
    y_values = []

    # Збираємо всі вертикальні пари
    # Для кожного стовпця j ітерація від 0 до N-2
    # Пара (f(i, j), f(i+1, j))
    for j in range(M):
        for i in range(N - 1):
            x_values.append(matrix[i, j])
            y_values.append(matrix[i + 1, j])

    # Конвертуємо списки в numpy-масиви
    x_values = np.array(x_values)
    y_values = np.array(y_values)

    # Використовуємо np.corrcoef для обчислення кореляції
    corr_matrix = np.corrcoef(x_values, y_values)

    # Витягуємо кореляцію між x і y (елемент [0,1])
    r_xy = corr_matrix[0, 1]

    return r_xy


def horizontal_correlation_coefficient(matrix):
    """
    Обчислює коефіцієнт кореляції Пірсона між
    сусідніми горизонтальними пікселями в 2D матриці.

    Параметри:
    -----------
    matrix : np.ndarray
        Двовимірний масив розміром N x M (наприклад, 8 x 8).

    Повертає:
    -----------
    float
        Значення коефіцієнта кореляції в діапазоні [-1, 1].
    """

    # Перетворюємо matrix у numpy-масив (якщо він іще не numpy)
    matrix = np.asarray(matrix)
    N, M = matrix.shape

    # Списки для всіх пар (x_k, y_k)
    x_values = []
    y_values = []

    # Збираємо всі горизонтальні пари
    for i in range(N):
        for j in range(M - 1):
            x_values.append(matrix[i, j])
            y_values.append(matrix[i, j + 1])

    # Конвертуємо списки в numpy-масиви
    x_values = np.array(x_values)
    y_values = np.array(y_values)

    # Обчислюємо матрицю кореляції 2x2: [[corr_xx, corr_xy], [corr_yx, corr_yy]]
    corr_matrix = np.corrcoef(x_values, y_values)

    # Витягуємо кореляцію між x і y (елемент [0,1])
    r_xy = corr_matrix[0, 1]

    return r_xy


if __name__ == "__main__":
    np.random.seed(0)
    example_matrix = np.random.randint(0, 256, size=(8, 8))

    cor_d = diagonal_correlation_coefficient(example_matrix)
    cor_h = horizontal_correlation_coefficient(example_matrix)
    cor_v = vertical_correlation_coefficient(example_matrix)
    print("Діагональна (вниз-вправо) кореляція сусідніх елементів:", cor_d)
    print("Горизонтальна кореляція сусідніх елементів:", cor_h)
    print("Вертикальна кореляція сусідніх елементів:", cor_v)
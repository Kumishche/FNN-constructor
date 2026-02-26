import numpy as np


def generate_dataset(
    n_samples=1000,
    test_ratio=0.2,
    noise_std=0.0,
    seed=42
):
    """
    Генерация датасета:
    y = 3*x1 + 2*(x2)^2 - (x3)^3
    """

    np.random.seed(seed)

    # Генерация признаков
    X = np.random.uniform(-2, 2, size=(n_samples, 3))

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]

    # Истинная функция
    y = 3 * x1 + 2 * (x2 ** 2) - (x3 ** 3)

    # Добавление шума (опционально)
    if noise_std > 0:
        y += np.random.normal(0, noise_std, size=n_samples)

    # Приводим y к форме (n_samples, 1)
    y = y.reshape(-1, 1)

    # Перемешивание
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    # Разделение
    test_size = int(n_samples * test_ratio)

    X_test = X[:test_size]
    y_test = y[:test_size]

    X_train = X[test_size:]
    y_train = y[test_size:]

    return X_train, y_train, X_test, y_test
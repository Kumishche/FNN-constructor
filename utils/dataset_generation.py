import numpy as np


def generate_dataset(
    features=3,
    n_samples=1000,
    test_ratio=0.2,
    noise_std=0.0,
    seed=52
):
    """
    Генерация датасета:
    y = n*x_1 - (n-1)*(x_2)^2 + (n-2)*(x_3)^3 - ... + 1*(x_n)^n
    """

    # np.random.seed(seed)

    # Генерация признаков
    X = np.random.uniform(-2, 2, size=(n_samples, features))
    y = 0
    
    for i in range(features):
        y += (features-i)*(X[:, i]**(i+1))
        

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
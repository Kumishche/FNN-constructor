import numpy as np


def generate_dataset(
    features=3,
    n_samples=1000,
    test_ratio=0.2,
    noise_std=0.0,
    seed=52
):
    X = np.random.uniform(-2, 2, size=(n_samples, features))
    y = 0
    
    for i in range(features):
        # y += (features-i)*(X[:, i]**(i+1))
        sign = (-1) ** (i + 1)
        y += sign * (1 / (i + 1)) * (X[:, i] ** 2)
        y += np.sin((i + 1) * X[:, i]) / (i + 1)
        

    if noise_std > 0:
        y += np.random.normal(0, noise_std, size=n_samples)

    y = y.reshape(-1, 1)

    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    test_size = int(n_samples * test_ratio)

    X_test = X[:test_size]
    y_test = y[:test_size]

    X_train = X[test_size:]
    y_train = y[test_size:]

    return X_train, y_train, X_test, y_test
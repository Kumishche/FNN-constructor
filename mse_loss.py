"""MSELoss — фрагмент кода для мутационного тестирования."""
import numpy as np


class MSELoss:
    def __init__(self):
        self.prediction = None
        self.target = None
        self._loss = None

    def __call__(self, prediction, target):
        self.prediction = prediction
        self.target = target
        self._loss = np.mean((prediction - target) ** 2)
        return self

    def item(self):
        return float(self._loss)

    def backward(self):
        n = self.prediction.size
        return 2 * (self.prediction - self.target) / n

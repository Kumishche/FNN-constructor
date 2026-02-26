import numpy as np

class Sigmoid:
    def forward(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def backward(self, z):
        s = self.forward(z)
        return s * (1 - s)
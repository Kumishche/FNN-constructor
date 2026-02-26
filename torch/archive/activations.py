import numpy as np

class Sigmoid:
    def __init__(self):
        self.z = None

    def forward(self, z):
        self.z = z
        return 1.0 / (1.0 + np.exp(-z))

    def backward(self, grad_output):
        s = 1.0 / (1.0 + np.exp(-self.z))
        return grad_output * s * (1 - s)


class ReLU:
    def __init__(self):
        self.z = None

    def forward(self, z):
        self.z = z
        return np.maximum(0, z)

    def backward(self, grad_output):
        grad = np.zeros_like(self.z)
        grad[self.z > 0] = 1
        return grad_output * grad
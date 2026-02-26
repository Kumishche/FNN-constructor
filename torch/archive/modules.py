import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        self.weights = np.random.randn(out_features, in_features)
        self.bias = np.random.randn(out_features, 1)

        self.input = None
        self.z = None

        self.grad_w = np.zeros_like(self.weights)
        self.grad_b = np.zeros_like(self.bias)

    def forward(self, x):
        self.input = x
        self.z = np.dot(self.weights, x) + self.bias
        return self.z

    def backward(self, grad_output):
        self.grad_w = np.dot(grad_output, self.input.T)
        self.grad_b = grad_output

        return np.dot(self.weights.T, grad_output)

    def parameters(self):
        return [(self.weights, self.grad_w),
                (self.bias, self.grad_b)]
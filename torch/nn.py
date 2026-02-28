import numpy as np

class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self):
        params = []
        for layer in self.layers:
            if hasattr(layer, "parameters"):
                params.extend(layer.parameters())
        return params
    


class Linear:
    def __init__(self, in_features, out_features):
        self.weights = np.random.randn(out_features, in_features) * np.sqrt(2 / in_features)
        self.bias = np.zeros((1, out_features)) * np.sqrt(2 / in_features)

        self.input = None
        self.z = None

        self.grad_w = np.zeros_like(self.weights)
        self.grad_b = np.zeros_like(self.bias)

    def forward(self, x):
        self.input = x
        self.z = x @ self.weights.T + self.bias
        return self.z

    def backward(self, grad_output):
        batch_size = self.input.shape[0]
        self.grad_w = grad_output.T @ self.input / batch_size
        self.grad_b = np.sum(grad_output, axis=0, keepdims=True) / batch_size

        return grad_output @ self.weights

    def parameters(self):
        return [
            (self.weights, self.grad_w),
            (self.bias, self.grad_b)
        ]
    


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



class MAELoss:
    def __init__(self):
        self.prediction = None
        self.target = None
        self._loss = None

    def __call__(self, prediction, target):
        self.prediction = prediction
        self.target = target
        self._loss = np.mean(abs(prediction - target))
        return self

    def item(self):
        return float(self._loss)

    def backward(self):
        return np.sign(self.prediction - self.target)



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
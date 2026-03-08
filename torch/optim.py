import numpy as np


class SGD:
    def __init__(self, model, lr=0.001):
        self.model = model
        self.lr = lr

    def step(self):
        for i in range(len(self.model.layers)):
            if hasattr(self.model.layers[i], "parameters"):
                self.model.layers[i].weights -= self.lr*self.model.layers[i].grad_w
                self.model.layers[i].bias -= self.lr*self.model.layers[i].grad_b         

    def zero_grad(self):
        for i in range(len(self.model.layers)):
            if hasattr(self.model.layers[i], "parameters"):
                self.model.layers[i].grad_w = 0
                self.model.layers[i].grad_b = 0   


class AdamW:
    def __init__(self, model, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        self.model = model
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        self.t = 0
        self._state = {}

        for layer in self.model.layers:
            if hasattr(layer, "parameters"):
                self._state[id(layer)] = {
                    'm_w': np.zeros_like(layer.weights),
                    'v_w': np.zeros_like(layer.weights),
                    'm_b': np.zeros_like(layer.bias),
                    'v_b': np.zeros_like(layer.bias),
                }

    def step(self):
        self.t += 1

        for i in range(len(self.model.layers)):
            if not hasattr(self.model.layers[i], "parameters"):
                continue

            state = self._state[id(self.model.layers[i])]

            grad_w = self.model.layers[i].grad_w
            grad_b = self.model.layers[i].grad_b

            state['m_w'] = self.beta1 * state['m_w'] + (1 - self.beta1) * grad_w
            state['v_w'] = self.beta2 * state['v_w'] + (1 - self.beta2) * (grad_w ** 2)
            state['m_b'] = self.beta1 * state['m_b'] + (1 - self.beta1) * grad_b
            state['v_b'] = self.beta2 * state['v_b'] + (1 - self.beta2) * (grad_b ** 2)

            m_w_hat = state['m_w'] / (1 - self.beta1 ** self.t)
            v_w_hat = state['v_w'] / (1 - self.beta2 ** self.t)
            m_b_hat = state['m_b'] / (1 - self.beta1 ** self.t)
            v_b_hat = state['v_b'] / (1 - self.beta2 ** self.t)

            self.model.layers[i].weights -= self.lr * (m_w_hat / (np.sqrt(v_w_hat) + self.epsilon) + self.weight_decay * self.model.layers[i].weights)
            self.model.layers[i].bias -= self.lr * (m_b_hat / (np.sqrt(v_b_hat) + self.epsilon) + self.weight_decay * self.model.layers[i].bias)

    def zero_grad(self):
        for i in range(len(self.model.layers)):
            if hasattr(self.model.layers[i], "parameters"):
                self.model.layers[i].grad_w = 0
                self.model.layers[i].grad_b = 0   
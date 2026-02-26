class SGD:
    def __init__(self, parameters, lr=0.01, momentum=0.0):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum

        self.velocity = [0 for _ in parameters]

    def step(self):
        for i, (param, grad) in enumerate(self.parameters):
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * grad
            param += self.velocity[i]

    def zero_grad(self):
        for param, grad in self.parameters:
            grad.fill(0)
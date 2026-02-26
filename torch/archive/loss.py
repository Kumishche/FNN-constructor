import numpy as np

class MSELoss:
    def forward(self, prediction, target):
        return np.mean((prediction - target) ** 2)

    def backward(self, prediction, target):
        return 2 * (prediction - target)
    

class MAELoss:
    def forward(self, prediction, target):
        return np.mean(abs(prediction - target))

    def backward(self, prediction, target):
        return np.sign(prediction - target)
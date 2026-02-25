import random as rnd
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def derivative_sigmoid(z):
    return sigmoid(z) * (1 - sigmoid(z))


class Network(object):
    def __init__(self, size):
        self.num_of_layers = len(size)
        self.sizes = size
        self.b = [np.random.randn(y, 1) for y in size[1:]]
        self.w = [np.random.randn(y, x) for x, y in zip(size[:-1], size[1:])]

    def feed_forward(self, a):
        for b, w in zip(self.b, self.w):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def gradient_descent(self, training_data, eta, momentum, epochs, testing_data):
        n = len(list(training_data))
        
        old_ws_1 = self.w
        old_ws_2 = old_ws_1
        old_bs_1 = self.b
        old_bs_2 = old_bs_1
        
        for j in range(epochs):
            sum_delta_b = [np.zeros(b.shape) for b in self.b]
            sum_delta_w = [np.zeros(w.shape) for w in self.w]
            for k in range(n):
                delta_b, delta_w = self.back_prop(training_data[k][0], training_data[k][1])
                sum_delta_b = [sdb + db for sdb, db in zip(sum_delta_b, delta_b)]
                sum_delta_w = [sdw + dw for sdw, dw in zip(sum_delta_w, delta_w)]
                
            old_ws_2 = self.w
            old_bs_2 = self.b
            
            self.w = [w - (eta / len(training_data)) * sdw \
                      + momentum * (w - old_w) \
                      for w, sdw, old_w in zip(self.w, sum_delta_w, old_ws_1)]
            self.b = [b - (eta / len(training_data)) * sdb \
                      + momentum * (b - old_b) \
                      for b, sdb, old_b in zip(self.b, sum_delta_b, old_bs_1)]
           
            if j > 0: 
                old_ws_1 = old_ws_2
                old_bs_1 = old_bs_2
             
            print(f'Epoch {j}: {self.evaluate(testing_data)} / {len(testing_data)}')

    def back_prop(self, x, y):
        delta_b = [np.zeros(b.shape) for b in self.b]
        delta_w = [np.zeros(w.shape) for w in self.w]
        activations = [x]
        zs = []
        for b, w in zip(self.b, self.w):
            z = np.dot(w, activations[-1]) + b
            zs.append(z)
            activations.append(sigmoid(z))
        delta = (activations[-1] - y) * derivative_sigmoid(zs[-1])
        delta_b[-1] = delta
        delta_w[-1] = np.dot(delta, activations[-2].transpose())
        for i in range(2, len(delta_b) + 1):
            delta = np.dot(self.w[-i + 1].transpose(), delta) * derivative_sigmoid(zs[-i])
            delta_b[-i] = delta
            delta_w[-i] = np.dot(delta, activations[-i-1].transpose())
        return (delta_b, delta_w)

    def evaluate(self, testing_data):
        sum = 0
        eps = 0.001
        for [x, y] in testing_data:
            res = self.feed_forward(x)
            for i in range(len(res)):
                if res[i] >= y[i] + eps or res[i] <= y[i] - eps:
                    break
            else:
                sum += 1
        return sum
    

def f1(x1, x2, x3):
    return sigmoid(0.2*x1 - 1*x2 + 0.8*x3 - 0.5)
def f2(x1, x2, x3):
    return sigmoid(-0.5*x1 + 0.9*x2 + 0.23*x3 - 0.18)

np.random.seed(42)

training_data = [([x1, x2, x3], [f1(x1, x2, x3), f2(x1, x2, x3)]) for x1, x2, x3 in zip(np.random.rand(1000), np.random.rand(1000), np.random.rand(1000))]
training_inputs = [np.reshape(x[0], (3, 1)) for x in training_data]
training_results = [np.reshape(x[1], (2, 1)) for x in training_data]
training_data = [(x, y) for x, y in zip(training_inputs, training_results)]
testing_data = [([x1, x2, x3], [f1(x1, x2, x3), f2(x1, x2, x3)]) for x1, x2, x3 in zip(np.random.rand(100), np.random.rand(100), np.random.rand(100))]
testing_inputs = [np.reshape(x[0], (3, 1)) for x in testing_data]
testing_results = [np.reshape(x[1], (2, 1)) for x in testing_data]
testing_data = [(x, y) for x, y in zip(testing_inputs, testing_results)]

Net = Network([3, 2])
Net.gradient_descent(training_data, 5, 0.9, 180, testing_data) 
Net.feed_forward(np.reshape([0.672702994208898, 0.0926254830513672, 0.5533711897497718], (3, 1)))
Net.feed_forward(np.reshape([0.7966813971913723, 0.7483843496762314, 0.50313247255154], (3, 1)))


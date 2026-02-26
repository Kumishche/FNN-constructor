
# def f1(x1, x2, x3):
#     return sigmoid(0.2*x1 - 1*x2 + 0.8*x3 - 0.5)
# def f2(x1, x2, x3):
#     return sigmoid(-0.5*x1 + 0.9*x2 + 0.23*x3 - 0.18)

# np.random.seed(42)

# training_data = [([x1, x2, x3], [f1(x1, x2, x3), f2(x1, x2, x3)]) for x1, x2, x3 in zip(np.random.rand(1000), np.random.rand(1000), np.random.rand(1000))]
# training_inputs = [np.reshape(x[0], (3, 1)) for x in training_data]
# training_results = [np.reshape(x[1], (2, 1)) for x in training_data]
# training_data = [(x, y) for x, y in zip(training_inputs, training_results)]
# testing_data = [([x1, x2, x3], [f1(x1, x2, x3), f2(x1, x2, x3)]) for x1, x2, x3 in zip(np.random.rand(100), np.random.rand(100), np.random.rand(100))]
# testing_inputs = [np.reshape(x[0], (3, 1)) for x in testing_data]
# testing_results = [np.reshape(x[1], (2, 1)) for x in testing_data]
# testing_data = [(x, y) for x, y in zip(testing_inputs, testing_results)]

# Net = Network([3, 2])
# Net.gradient_descent(training_data, 5, 0.9, 180, testing_data) 
# Net.feed_forward(np.reshape([0.672702994208898, 0.0926254830513672, 0.5533711897497718], (3, 1)))
# Net.feed_forward(np.reshape([0.7966813971913723, 0.7483843496762314, 0.50313247255154], (3, 1)))
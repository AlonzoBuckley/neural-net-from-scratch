import numpy as np

# create our sigmoid function
def sigmoid(x):
    # activation function: f(x) = 1/(1 + e^(-x))
    return 1/(1 + np.exp(-x))

class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def feedforward(self, inputs):
        # weight inputs, add bias, then use the activation function
        total = np.dot(self.weights, inputs) + self.bias
        return sigmoid(total)

#test case
weights = np.array([0, 1])  # weights
bias = 4  # bias
n = Neuron(weights, bias)

x = np.array([2, 3])  # inputs
print(n.feedforward(x))  # expected output: 0.999088948805599



    


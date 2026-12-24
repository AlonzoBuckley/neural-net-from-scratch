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

class NeuralNetwork:
    '''
        A neural Network with:
            2 inputs
            a hidden layer with 2 neurons (h1, h2)
            1 output neuron (o1)
       Each neuron has the same weights and bias
            w = [0, 1]
            b = 0
    '''
    def __init__(self):
        weights = np.array([0,1])
        bias = 0

        # hidden layer
        self.h1 = Neuron(weights, bias)
        self.h2 = Neuron(weights, bias)

        # output layer
        self.o1 = Neuron(weights, bias)

    def feedforward(self, x):
        # all neurons will use the Neuron class feedforward function
        output_h1 = self.h1.feedforward(x)
        output_h2 = self.h2.feedforward(x)

        # the inputs of o1 are the outputs of h1 and h2
        output_o1 = self.o1.feedforward(np.array([output_h1, output_h2]))
        
        return output_o1

#testing the neural network

network = NeuralNetwork()
x = np.array([2, 3])  # inputs
print(network.feedforward(x))  # expected output: 0.721632560951842  

       

'''
#test case
weights = np.array([0, 1])  # weights
bias = 4  # bias
n = Neuron(weights, bias)

x = np.array([2, 3])  # inputs
print(n.feedforward(x))  # expected output: 0.999088948805599 
'''



    


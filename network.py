import numpy as np

# create our sigmoid function
def sigmoid(x):
    # activation function: f(x) = 1/(1 + e^(-x))
    return 1/(1 + np.exp(-x))

# create our derivative of sigmoid function
def sigmoid_derivative(x):
    # derivative of sigmoid function: f'(x) = f(x) * (1 - f(x))
    return sigmoid(x) * (1 - sigmoid(x))

# creat our mean squared error loss function
def mse_loss(y_true, y_pred):
    # y_true and y_pred are numpy arrays of the same shape.
    return ((y_true - y_pred) ** 2).mean()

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

'''
# testing the mse_loss function
y_true = np.array([1, 0, 0, 1])  # true labels
y_pred = np.array([0, 0, 0, 0]) # predicted labels
print(mse_loss(y_true, y_pred))  # expected output: 0.5
'''

'''
# testing the sigmoid_derivative function
sigmoid_input = 0
derivative_output = sigmoid_derivative(sigmoid_input)
print(derivative_output)  # expected output: 0.25 
'''

'''
# testing the neural network
network = NeuralNetwork()
x = np.array([2, 3])  # inputs
print(network.feedforward(x))  # expected output: 0.721632560951842  
'''

       

'''
#test case
weights = np.array([0, 1])  # weights
bias = 4  # bias
n = Neuron(weights, bias)

x = np.array([2, 3])  # inputs
print(n.feedforward(x))  # expected output: 0.999088948805599 
'''



    


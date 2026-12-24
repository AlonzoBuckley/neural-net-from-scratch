import numpy as np

# create our sigmoid function
def sigmoid(x):
    # activation function: f(x) = 1/(1 + e^(-x))
    return 1/(1 + np.exp(-x))


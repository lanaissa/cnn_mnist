#This code defines a generic activation layer class for a neural network that you can plug any activation function into.
# Imports NumPy and a base Layer class that Activation will inherit from.

import numpy as np
from layer import Layer
#  Activation is a subclass of Layer.
#class Layer is an interface with only the general design of any layer class
#The constructor takes two callables:
#  activation: the activation function (e.g. ReLU, sigmoid, tanh).
#  activation_prime: the derivative of that activation function, used for backprop.
#  It stores them so the layer can use them in forward and backward.

class Activation(Layer):
    def __init__(self, activation, activation_prime):
        self.activation = activation
        self.activation_prime = activation_prime
# forward is called during the forward pass.
#  It:
#  Saves the input (self.input) because it will be needed later to compute gradients.
#  Applies the activation function elementwise and returns the result.

    def forward(self, input):
        self.input = input
        return self.activation(self.input)


# backward is called during backpropagation.
#  output_gradient is ∂L/∂(output of this layer (loss value)), coming from the next layer.
#  self.activation_prime(self.input) computes the derivative of the activation (loss value) at the stored input: ∂(activation)/∂(input).
#  By the chain rule, ∂L/∂(input) = ∂L/∂(output) ⊙ ∂(output)/∂(input), which is implemented as elementwise multiplication (np.multiply).
#  learning_rate is accepted but unused here because activation layers have no trainable parameters.
    def backward(self, output_gradient, learning_rate):
        return np.multiply(output_gradient, self.activation_prime(self.input))
    
    #This class Applies an arbitrary activation in forward. Returns the gradient w.r.t. its input in backward using the activation’s derivative and the chain rule.
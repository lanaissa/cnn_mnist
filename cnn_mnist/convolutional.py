
import numpy as np
from scipy import signal
from layer import Layer

# Convolutional layer class for a neural network.
# Implements forward and backward passes for convolution operations.
# Inherits from a base Layer class.
# The constructor initializes the layer with:
#  input_shape: shape of the input data (depth, height, width). The input depth is the number of input channels.
#  kernel_size: size of the convolutional kernels (assumed square).
#  depth: number of output feature maps (kernels).
class Convolutional(Layer):
    def __init__(self, input_shape, kernel_size, depth):
        input_depth, input_height, input_width = input_shape
        self.depth = depth
        self.input_shape = input_shape
        self.input_depth = input_depth
        #This assumes: stride = 1
        #  no padding (“valid” convolution)
        #  So output height/width shrink by kernel_size - 1.
        self.output_shape = (depth, input_height - kernel_size + 1, input_width - kernel_size + 1)
       #each kernel is kernel_size x kernel_size.
        self.kernels_shape = (depth, input_depth, kernel_size, kernel_size)
        self.kernels = np.random.randn(*self.kernels_shape)
        #self.biases is initialized with shape equal to the full output volume.
        # That means this implementation uses a different bias value for every output position and channel, not a single bias per filter (which is more typical). It’s still valid, just more parameters.
        self.biases = np.random.randn(*self.output_shape)

# forward computes the output of the convolutional layer during the forward pass.
#  It:
#  Takes input data and applies convolution with the kernels.
#  Adds biases to the convolved output.
#  Returns the resulting feature maps.  
    def forward(self, input):
        #Save the input for use in backprop.
        self.input = input
        # Start the output as the bias map. So bias is added before adding convolutions from each input channel.
        self.output = np.copy(self.biases)
        #i loops over filters.
        #j loops over input channels.
        for i in range(self.depth):
            for j in range(self.input_depth):
                self.output[i] += signal.correlate2d(self.input[j], self.kernels[i, j], "valid")
        return self.output
#signal.correlate2d computes a 2D cross-correlation:
#  Similar to convolution but without flipping the kernel. For learning CNNs, correlation vs convolution is fine; the learnable weights absorb the difference.
#  For each filter i and each input channel j, it:
#  Takes the 2D slice self.input[j] (shape (H, W))
#  Correlates with the kernel self.kernels[i, j] (shape (k, k))
#  Adds the result to self.output[i].
#--------------------------------------------------------------
# backward computes gradients and updates parameters during backpropagation.
#  output_gradient is ∂L/∂(output of this layer), coming from the next layer. (original output)
#  learning_rate is used to update the kernels and biases.
#  kernels_gradient will hold ∂L/∂(kernels).
#  input_gradient will hold ∂L/∂(input), which this method returns.


    def backward(self, output_gradient, learning_rate):
        kernels_gradient = np.zeros(self.kernels_shape)
        input_gradient = np.zeros(self.input_shape)

        for i in range(self.depth):
            for j in range(self.input_depth):
                kernels_gradient[i, j] = signal.correlate2d(self.input[j], output_gradient[i], "valid") 
#  Derivative ∂L/∂kernel is the correlation of input with output_gradient[i] (chain rule). because the gradient of the kernel depends on how much each input patch contributed to the output error signal. so not just the error alone.
#the gradient of the kernel Learns what pattern to respond to, not just when to fire, so it controls how strongly each input patch affects the output.
                input_gradient[j] += signal.convolve2d(output_gradient[i], self.kernels[i, j], "full")
                #Gradients from all filters i are summed into input_gradient[j].
# To backpropagate to the input, we convolve the gradient at the output (the original output of this layer)with the kernel. The "full" mode effectively spreads the gradient back over the input area
        self.kernels -= learning_rate * kernels_gradient
        self.biases -= learning_rate * output_gradient
        #Update parameters via gradient descent.
        #Since biases has the same shape as the output, its gradient is simply output_gradient (∂L/∂bias = ∂L/∂output, because output = conv + bias)
        #the gradient of the bias reflects only “how wrong” the output is
    # Changing the bias by a small amount changes the output by exactly the same amount. Therefore, the bias receives the same gradient signal as the neuron’s output.
        return input_gradient

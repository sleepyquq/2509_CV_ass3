import numpy as np
from classifier import Classifier
from layers import fc_forward, fc_backward, relu_forward, relu_backward


class TwoLayerNet(Classifier):
    """
    A neural network with two layers, using a ReLU nonlinearity on its one
    hidden layer. That is, the architecture should be:

    input -> FC layer -> ReLU layer -> FC layer -> scores
    """
    def __init__(self, input_dim=3072, num_classes=10, hidden_dim=512,
                 weight_scale=1e-3):
        """
        Initialize a new two layer network.

        Inputs:
        - input_dim: The number of dimensions in the input.
        - num_classes: The number of classes over which to classify
        - hidden_dim: The size of the hidden layer
        - weight_scale: The weight matrices of the model will be initialized
          from a Gaussian distribution with standard deviation equal to
          weight_scale. The bias vectors of the model will always be
          initialized to zero.
        """
        #######################################################################
        # TODO: Initialize the weights and biases of a two-layer network.     #
        #######################################################################
        self.params = {}
        
        # 第一层权重和偏置 (输入层到隐藏层)
        self.params['W1'] = np.random.normal(0, weight_scale, (input_dim, hidden_dim))
        self.params['b1'] = np.zeros(hidden_dim)
        
        # 第二层权重和偏置 (隐藏层到输出层)
        self.params['W2'] = np.random.normal(0, weight_scale, (hidden_dim, num_classes))
        self.params['b2'] = np.zeros(num_classes)
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################

    def parameters(self):
        params = None
        #######################################################################
        # TODO: Build a dict of all learnable parameters of this model.       #
        #######################################################################
        params = self.params
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
        return params

    def forward(self, X):
        scores, cache = None, None
        #######################################################################
        # TODO: Implement the forward pass to compute classification scores   #
        # for the input data X. Store into cache any data that will be needed #
        # during the backward pass.                                           #
        #######################################################################
        # 第一层全连接 + ReLU激活
        hidden_layer, fc1_cache = fc_forward(X, self.params['W1'], self.params['b1'])
        relu_output, relu_cache = relu_forward(hidden_layer)
        
        # 第二层全连接 (输出分数)
        scores, fc2_cache = fc_forward(relu_output, self.params['W2'], self.params['b2'])
        
        # 存储中间结果用于反向传播
        cache = (fc1_cache, relu_cache, fc2_cache)
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
        return scores, cache

    def backward(self, grad_scores, cache):
        grads = {}
        #######################################################################
        # TODO: Implement the backward pass to compute gradients for all      #
        # learnable parameters of the model, storing them in the grads dict   #
        # above. The grads dict should give gradients for all parameters in   #
        # the dict returned by model.parameters().                            #
        #######################################################################
        # 从缓存中提取前向传播的中间结果
        fc1_cache, relu_cache, fc2_cache = cache
        
        # 第二层全连接的反向传播
        grad_relu_output, grads['W2'], grads['b2'] = fc_backward(grad_scores, fc2_cache)
        
        # ReLU层的反向传播
        grad_hidden_layer = relu_backward(grad_relu_output, relu_cache)
        
        # 第一层全连接的反向传播
        grad_X, grads['W1'], grads['b1'] = fc_backward(grad_hidden_layer, fc1_cache)
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
        return grads
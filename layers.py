import numpy as np

def fc_forward(x, w, b):
    """
    Computes the forward pass for a fully-connected layer.
    """
    out = None
    ###########################################################################
    # TODO: Implement the forward pass. Store the result in out.              #
    ###########################################################################
    # 全连接层前向传播: out = x * w + b
    out = x.dot(w) + b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache

def fc_backward(grad_out, cache):
    """
    Computes the backward pass for a fully-connected layer.
    """
    x, w, b = cache
    grad_x, grad_w, grad_b = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for the fully-connected layer         #
    ###########################################################################
    # 计算梯度: 
    # grad_x = grad_out * w^T
    # grad_w = x^T * grad_out  
    # grad_b = sum(grad_out, axis=0)
    grad_x = grad_out.dot(w.T)
    grad_w = x.T.dot(grad_out)
    grad_b = np.sum(grad_out, axis=0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return grad_x, grad_w, grad_b

def relu_forward(x):
    """
    Computes the forward pass for the Rectified Linear Unit (ReLU) nonlinearity
    """
    out = None
    ###########################################################################
    # TODO: Implement the ReLU forward pass.                                  #
    ###########################################################################
    # ReLU激活函数: out = max(0, x)
    out = np.maximum(0, x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache

def relu_backward(grad_out, cache):
    """
    Computes the backward pass for a Rectified Linear Unit (ReLU) nonlinearity
    """
    grad_x, x = None, cache
    ###########################################################################
    # TODO: Implement the ReLU backward pass.                                 #
    ###########################################################################
    # ReLU反向传播: grad_x = grad_out * (x > 0)
    grad_x = grad_out * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return grad_x

def softmax_loss(x, y):
    """
    Computes the loss and gradient for softmax (cross-entropy) loss function.
    """
    loss, grad_x = None, None
    ###########################################################################
    # TODO: Implement softmax loss                                            #
    ###########################################################################
    N = x.shape[0]
    
    # 使用max-subtraction技巧确保数值稳定性
    max_vals = np.max(x, axis=1, keepdims=True)
    exp_scores = np.exp(x - max_vals)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    
    # 计算交叉熵损失
    correct_log_probs = -np.log(probs[np.arange(N), y])
    loss = np.sum(correct_log_probs) / N
    
    # 计算梯度
    grad_x = probs.copy()
    grad_x[np.arange(N), y] -= 1
    grad_x /= N
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, grad_x

def l2_regularization(w, reg):
    """
    Computes loss and gradient for L2 regularization of a weight matrix
    """
    loss, grad_w = None, None
    ###########################################################################
    # TODO: Implement L2 regularization.                                      #
    ###########################################################################
    # L2正则化损失: loss = (reg/2) * sum(w^2)
    loss = (reg / 2) * np.sum(w * w)
    
    # L2正则化梯度: grad_w = reg * w
    grad_w = reg * w
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, grad_w
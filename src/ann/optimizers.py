"""
Optimization Algorithms
Implements: sgd, momentum, nag, & rmsprop
"""

import numpy as np 

class Optmizer:
    
    def __init__(self, optimizer_type, lr, weight_decay=0.0, beta=0.9, eps=1e-8):
        """
        optimizer_type : "sgd", "momentum", "nag", "rmsprop"
        lr             : learning rate
        weight_decay   : L2 regularization coefficient (applied to W only)
        beta           : momentum coefficient / RMSProp decay factor
        eps            : small constant for RMSProp numerical stability
        """

        
        if optimizer_type not in ["sgd" , "momentum", "nag", "rmsprop"] : 
            raise ValueError(f"Unsupported optimizer: '{optimizer_type}'." 
                             f"Choose from 'sgd' , 'momentum', 'nag' , 'rmsprop' .")
        
        self.optimizer_type = optimizer_type 
        self.lr = lr 
        self.weight_decay = weight_decay
        self.eps = eps 

        self.state = {}
        self.initialized = False 

    def _init_state(self,layers ):
        """
        Initialize optimizer state to zeros matching each layer's W, b shapes.
        Called once on the first step().
        """

        for i, layer in enumerate(layers): 
            if self.optimizer_type in ["momentum" , "nag"]: 
                self.state[i] = {
                    "v_W" : np.zeros_like(layer.W),
                    "v_b" : np.zeros_like(layer.b),
                }

            elif self.optimizer_type == "rmsprop":
                self.state[i] = {
                    "s_W" : np.zeros_like(layer.W),
                    "s_b" : np.zeros_like(layer.b),
                }

        self.initialized = True

    def step(self, layers):
        
        """
        Update weights for all layers using stored gradients.
        Assumes layer.grad_W and layer.grad_b are already computed by backward().

        layers: list of NeuralLayer objects
        """
         
        if not self._initialized: 
            self._init_state(layers)

        for i,layer in enumerate(layers) : 
            
            grad_W = layer.grad_W + self.weight_decay * layer.W 
            grad_b = layer.grad_b

            if self.optimizer_type == "sgd":
                self._sgd(layer, grad_W, grad_b)

            elif self.optimizer_type == "momentum":
                self._momentum(layer, i, grad_W, grad_b)

            elif self.optimizer_type == "nag":
                self._nag(layer, i, grad_W, grad_b)

            elif self.optimizer_type == "rmsprop":
                self._rmsprop(layer, i, grad_W, grad_b)
            

    def _sgd(self, layer, grad_W , grad_b):
        """
        Simple gradient descent.
        W = W - lr * grad_W
        """

        layer.W -= self.lr * grad_W 
        layer.b -= self.lr * grad_b

    def _momentum(self, layer, i, grad_W, grad_b):
        """
        Momentum update.
        v_W = beta * v_W + lr * grad_W
        W   = W - v_W
        """

        s = self.state[i]

        s['v_W'] = self.beta * s['v_W'] + self.lr * grad_W
        s['v_b'] = self.beta * s['v_b'] + self.lr * grad_b

        layer.W -= s['v_W']
        layer.b -= s['v_b']

    def _nag(self, layer, i, grad_W, grad_b):
        """
        Nesterov Accelerated Gradient.
        v_W_prev = v_W
        v_W      = beta * v_W + lr * grad_W
        W        = W - (1 + beta) * v_W + beta * v_W_prev
        """ 

        s = self.state[i]

        v_W_prev = s["v_W"].copy()
        v_b_prev = s["v_b"].copy()

        s['v_W'] = self.beta * s['v_W'] + self.lr * grad_W
        s['v_b'] = self.beta * s['v_b'] + self.lr * grad_b

        layer.W -= (1 + self.beta) * s['v_W'] - self.beta * v_W_prev
        layer.W -= (1 + self.beta) * s['v_W'] - self.beta * v_W_prev

    def _rmsprop(self, layer, i, grad_W, grad_b):
        """
        RMSProp update.
        s_W = beta * s_W + (1 - beta) * grad_W²
        W   = W - (lr / sqrt(s_W + eps)) * grad_W
        """
        
        s = self.state[i]

        s['v_W'] = self.beta * s['v_W'] + (1- self.beta)* grad_W **2 
        s['v_b'] = self.beta * s['v_b'] + (1- self.beta)* grad_b **2 
        
        layer.W -= (self.lr /np.sqrt(s['s_W'] + self.eps)) * grad_W
        layer.b -= (self.lr /np.sqrt(s['s_b'] + self.eps)) * grad_b
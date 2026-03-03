"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""

import numpy as np
from ann.activations import Activation


class NeuralLayer:
    def __init__(self, input_dim, output_dim, activation="none", weight_init="random"):
        """
        input_dim  : number of input features
        output_dim : number of neurons in this layer
        activation : "relu", "sigmoid", "tanh", "none" (for output layer)
        weight_init: "random", "xavier", "zeros"
        """
        self.input_dim = input_dim
        self.output_dim = output_dim

        # ── Weight Initialization ──────────────────────────────────────────
        if weight_init == "random":
            self.W = np.random.randn(input_dim, output_dim) * 0.01
        elif weight_init == "xavier":
            limit = np.sqrt(6.0 / (input_dim + output_dim))
            self.W = np.random.uniform(-limit, limit, (input_dim, output_dim))
        elif weight_init == "zeros":
            self.W = np.zeros((input_dim, output_dim))
        else:
            raise ValueError(f"Unsupported weight_init: '{weight_init}'. "
                             f"Choose from 'random', 'xavier', 'zeros'.")

        self.b = np.zeros((1, output_dim))  # always zero-initialized

        # ── Activation ────────────────────────────────────────────────────
        # Output layer passes activation="none" → no activation applied
        if activation == "none":
            self.activation = None
        else:
            self.activation = Activation(activation)

        # ── Gradient placeholders (autograder reads these) ────────────────
        self.grad_W = None
        self.grad_b = None

        # ── Cache for backward ────────────────────────────────────────────
        self.X = None  # input cached during forward

    def forward(self, X):
        """
        X: (batch, input_dim)
        Returns:
            A = activation(Z)  if hidden layer   → (batch, output_dim)
            Z                  if output layer   → (batch, output_dim)
        Caches X for backward pass.
        """
        self.X = X
        Z = X @ self.W + self.b                        # (batch, output_dim)

        if self.activation is not None:
            return self.activation.forward(Z)          # hidden layer
        return Z                                       # output layer: raw logits

    def backward(self, dA):
        """
        dA: upstream gradient
            - For hidden layers : gradient w.r.t. activation output  (batch, output_dim)
            - For output layer  : gradient w.r.t. logits from loss   (batch, output_dim)

        Computes and stores self.grad_W, self.grad_b (autograder requirement).
        Returns dX: gradient w.r.t. input X  (batch, input_dim) — passed to previous layer.

        NOTE: No division by batch_size here.
              Normalization is done once in ObjectiveFunction.backward().
        """
        # Step 1: pass through activation derivative (skip for output layer)
        if self.activation is not None:
            dZ = self.activation.backward(dA)          # (batch, output_dim)
        else:
            dZ = dA                                    # output layer: dA is already dZ

        # Step 2: gradients w.r.t. weights and bias
        self.grad_W = self.X.T @ dZ                    # (input_dim, output_dim)
        self.grad_b = np.sum(dZ, axis=0, keepdims=True)  # (1, output_dim)

        # Step 3: gradient w.r.t. input — passed upstream
        dX = dZ @ self.W.T                             # (batch, input_dim)

        return dX
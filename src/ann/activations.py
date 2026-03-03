"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh
"""

import numpy as np

class Activation:
    def __init__(self, activation_type):
        if activation_type not in ["relu", "sigmoid", "tanh"]:
            raise ValueError(f"Unsupported activation: {activation_type}")
        self.activation_type = activation_type
        self.Z = None  # cached input
        self.A = None  # cached output

    def forward(self, Z):
        self.Z = Z
        if self.activation_type == "relu":
            self.A = np.maximum(0, Z)
        elif self.activation_type == "sigmoid":
            self.A = 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))
        elif self.activation_type == "tanh":
            self.A = np.tanh(Z)
        return self.A

    def backward(self, dA):
        if self.activation_type == "relu":
            return dA * (self.Z > 0).astype(float)
        elif self.activation_type == "sigmoid":
            return dA * self.A * (1.0 - self.A)  # uses cached A, not recomputed
        elif self.activation_type == "tanh":
            return dA * (1.0 - self.A ** 2)       # uses cached A, not recomputed
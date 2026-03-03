"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)


Both functions:
- Accept raw logits (batch, C) from the network
- Accept integer labels y_true (batch,) from keras.datasets
- Apply softmax and one-hot conversion internally
- Return scalar loss on forward(), gradient w.r.t. logits on backward()
"""

import numpy as np


class ObjectiveFunction:
    def __init__(self, loss_type):
        if loss_type not in ["cross_entropy", "mse"]:
            raise ValueError(f"Unsupported loss: {loss_type}. Choose 'cross_entropy' or 'mse'")
        self.loss_type = loss_type

    def _softmax(self, logits):
        """
        Numerically stable softmax.
        logits: (batch, C)
        Returns probabilities: (batch, C)
        """
        shifted = logits - np.max(logits, axis=1, keepdims=True)  # subtract max per row
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _to_one_hot(self, y, n_classes=10):
        """
        Convert integer labels to one-hot encoding.
        y: (batch,)
        Returns: (batch, C)
        """
        one_hot = np.zeros((y.shape[0], n_classes))
        one_hot[np.arange(y.shape[0]), y] = 1.0
        return one_hot

    def forward(self, logits, y_true):
        """
        Compute scalar mean loss over batch.
        logits: (batch, C)
        y_true: (batch,) integer labels
        Returns: scalar
        """
        batch_size = logits.shape[0]
        probs = self._softmax(logits)
        y_one_hot = self._to_one_hot(y_true, n_classes=logits.shape[1])

        if self.loss_type == "cross_entropy":
            # clip to avoid log(0)
            probs_clipped = np.clip(probs, 1e-12, 1.0)
            loss = -np.sum(y_one_hot * np.log(probs_clipped)) / batch_size

        elif self.loss_type == "mse":
            loss = np.sum((probs - y_one_hot) ** 2) / batch_size

        return loss

    def backward(self, logits, y_true):
        """
        Compute gradient of loss w.r.t. logits.
        logits: (batch, C)
        y_true: (batch,) integer labels
        Returns: (batch, C)
        """
        batch_size = logits.shape[0]
        probs = self._softmax(logits)
        y_one_hot = self._to_one_hot(y_true, n_classes=logits.shape[1])

        if self.loss_type == "cross_entropy":
            # Combined softmax + cross-entropy gradient collapses cleanly
            # dL/dz = (p - y) / batch_size
            return (probs - y_one_hot) / batch_size

        elif self.loss_type == "mse":
            # Chain rule: dL/dz_i = (2/C) * p_i * [(p_i - y_i) - sum_j((p_j - y_j) * p_j)]
            diff = probs - y_one_hot                                  # (batch, C)
            correction = np.sum(diff * probs, axis=1, keepdims=True)  # (batch, 1)
            grad = (2.0 / logits.shape[1]) * probs * (diff - correction)
            return grad / batch_size
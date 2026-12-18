import numpy as np

from nn.activations import sigmoid
from nn.losses import binary_cross_entropy


class Neuron:
    def __init__(self, n_inputs, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.standard_normal((n_inputs, 1)) * 0.1
        self.b = np.zeros((1, 1))

    def forward(self, X):
        return sigmoid(X @ self.w + self.b)

    def train_step(self, X, y, lr):
        n = X.shape[0]
        p = self.forward(X)
        loss = binary_cross_entropy(p, y)

        dz = (p - y) / n
        dw = X.T @ dz
        db = dz.sum(axis=0, keepdims=True)

        self.w = self.w - lr * dw
        self.b = self.b - lr * db
        return loss

import numpy as np

from nn.activations import relu, relu_grad, softmax, tanh, tanh_grad


class Network:
    def __init__(self, sizes, hidden = "relu", seed = 0):
        self.sizes = sizes
        self.hidden = hidden
        self.weights = []
        self.biases = []
        rng = np.random.default_rng(seed)

        for (n_in, n_out) in zip(sizes[:-1], sizes[1:]):
            if hidden == "relu":
                scale = np.sqrt(2 / n_in)
            else:
                scale = np.sqrt(1 / n_in)

            self.weights.append(rng.normal(size=(n_in, n_out)) * scale)
            self.biases.append(np.zeros((1, n_out)))

    def forward(self, X):
        a = X
        self.layer_outputs = [X]
        last_idx = len(self.weights) - 1

        for i in range(len(self.weights)):
            z = a @ self.weights[i] + self.biases[i]
            if i == last_idx:
                a = softmax(z)
            elif self.hidden == "relu":
                a = relu(z)
            else:
                a = tanh(z)

            self.layer_outputs.append(a)

        return a

    def backward(self, Y):
        N = len(Y)
        L = len(self.weights)
        grads_w = [None] * L
        grads_b = [None] * L
        delta = (self.layer_outputs[L] - Y) / N 

        for i in range(L - 1, -1, -1):
            a_prev = self.layer_outputs[i]
            grads_w[i] = a_prev.T @ delta
            grads_b[i] = np.sum(delta, axis=0, keepdims=True)

            if i > 0:
                if self.hidden == "relu":
                    deriv = relu_grad(a_prev)
                else:
                    deriv = tanh_grad(a_prev)
                delta = (delta @ self.weights[i].T) * deriv

        return (grads_w, grads_b)

    def update(self, grads_w, grads_b, lr):
        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i] - lr * grads_w[i]
            self.biases[i] = self.biases[i] - lr * grads_b[i]

    def predict(self, X):
        return self.forward(X).argmax(axis=1)
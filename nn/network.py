import numpy as np

from nn.activations import relu, softmax, tanh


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
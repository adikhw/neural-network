import numpy as np

from nn.losses import cross_entropy


def one_hot(labels, n):
    result = np.zeros((len(labels), n))
    for i in range(len(labels)):
        result[i, labels[i]] = 1
    return result


def iterate_batches(X, Y, batch_size, rng):
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start : start + batch_size]
        yield X[idx], Y[idx]


def train(net, X, Y, epochs, lr, batch_size, on_epoch=None, seed=0):
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        losses = []

        for xb, yb in iterate_batches(X, Y, batch_size, rng):
            probs = net.forward(xb)
            losses.append(cross_entropy(probs, yb))
            grads_w, grads_b = net.backward(yb)
            net.update(grads_w, grads_b, lr)

        history.append(float(np.mean(losses)))

        if on_epoch is not None:
            on_epoch(epoch, history)

    return history
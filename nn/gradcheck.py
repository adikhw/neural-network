import numpy as np

from nn.losses import cross_entropy


def gradient_check(net, X, Y, eps=1e-5):
    net.forward(X)
    grads_w, grads_b = net.backward(Y)
    params = net.weights + net.biases
    grads = grads_w + grads_b
    worst = 0

    for param, grad in zip(params, grads):
        for idx in np.ndindex(param.shape):
            real = param[idx]

            param[idx] = real + eps
            plus = cross_entropy(net.forward(X), Y)
            param[idx] = real - eps
            minus = cross_entropy(net.forward(X), Y)
            param[idx] = real

            number = (plus - minus) / (2 * eps)
            den = max(1e-8, abs(number) + abs(grad[idx]))
            error = abs(number - grad[idx]) / den
            worst = max(worst, error)

    return worst
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(0, z)


def tanh_grad(a):
    return 1 - a ** 2


def relu_grad(a):
    return (a > 0).astype(float)


def softmax(z):
  shift = z - np.max(z, axis=1, keepdims=True)
  e = np.exp(shift)
  return e / np.sum(e, axis=1, keepdims=True)

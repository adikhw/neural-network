import numpy as np

def binary_cross_entropy(probs, y):
    p = np.clip(probs, 1e-12, 1 - 1e-12)
    per_example = -(y * np.log(p) + (1 - y) * np.log(1 - p))

    return float(np.mean(per_example))


def cross_entropy(probs, Y):
    p = np.clip(probs, 1e-12, 1 - 1e-12)
    per_example = -np.sum(Y * np.log(p), axis=1)

    return float(np.mean(per_example))  
import numpy as np

from nn.losses import binary_cross_entropy, cross_entropy


def test_perfect_prediction_has_tiny_loss():
    y = np.array([[1.0], [0.0]])
    assert binary_cross_entropy(y, y) < 1e-6


def test_wrong_prediction_has_bigger_loss_than_unsure():
    y = np.array([[1.0]])
    wrong = binary_cross_entropy(np.array([[0.1]]), y)
    unsure = binary_cross_entropy(np.array([[0.5]]), y)
    assert wrong > unsure


def test_cross_entropy_of_uniform_guess():
    probs = np.full((2, 4), 0.25)
    Y = np.eye(4)[:2]
    assert np.isclose(cross_entropy(probs, Y), np.log(4))
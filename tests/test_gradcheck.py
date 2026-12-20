import numpy as np

from nn.gradcheck import gradient_check
from nn.network import Network
from nn.train import one_hot


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 3))
    Y = one_hot(np.array([0, 1, 0, 1, 1]), 2)
    net = Network([3, 4, 2], hidden="tanh", seed=1)
    assert gradient_check(net, X, Y) < 1e-5
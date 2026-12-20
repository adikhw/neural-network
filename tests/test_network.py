import numpy as np

from nn.network import Network


def test_forward_shape_and_probabilities():
    net = Network([3, 5, 4], hidden="relu")
    out = net.forward(np.ones((6, 3)))
    assert out.shape == (6, 4)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_weight_shapes():
    net = Network([3, 5, 4])
    assert [w.shape for w in net.weights] == [(3, 5), (5, 4)]
    assert [b.shape for b in net.biases] == [(1, 5), (1, 4)]


def test_same_seed_gives_same_network():
    X = np.ones((2, 3))
    assert np.allclose(Network([3, 4, 2], seed=7).forward(X),
                       Network([3, 4, 2], seed=7).forward(X))
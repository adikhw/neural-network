# tests/test_train.py
import numpy as np

from nn.network import Network
from nn.train import iterate_batches, one_hot, train

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
LABELS = np.array([0, 1, 1, 0])


def test_one_hot():
    assert np.array_equal(one_hot(np.array([1, 0]), 3), [[0, 1, 0], [1, 0, 0]])


def test_batches_cover_every_row_once():
    data = np.arange(10).reshape(10, 1)
    rng = np.random.default_rng(0)
    seen = [v for xb, _ in iterate_batches(data, data, 3, rng) for v in xb[:, 0]]
    assert sorted(seen) == list(range(10))


def test_network_learns_xor():
    net = Network([2, 4, 2], hidden="tanh", seed=0)
    history = train(net, X, one_hot(LABELS, 2), epochs=2000, lr=0.5, batch_size=4)
    assert history[-1] < history[0]
    assert np.array_equal(net.predict(X), LABELS)
import numpy as np
import pytest

from nn.neuron import Neuron

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)


@pytest.mark.parametrize("labels", [[0, 0, 0, 1], [0, 1, 1, 1]])
def test_neuron_learns_gate(labels):
    y = np.array(labels, dtype=float).reshape(4, 1)
    neuron = Neuron(2, seed=0)
    for _ in range(2000):
        neuron.train_step(X, y, lr=1.0)
    assert np.array_equal((neuron.forward(X) > 0.5).astype(float), y)
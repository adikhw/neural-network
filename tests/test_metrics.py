import numpy as np

from nn.metrics import accuracy, confusion_matrix, wrong_indices


class FakeNet:
    def predict(self, X):
        return np.array([0, 1, 1])


def test_accuracy():
    assert np.isclose(accuracy(FakeNet(), None, np.array([0, 1, 0])), 2 / 3)


def test_confusion_matrix_rows_are_truth():
    m = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), n=2)
    assert np.array_equal(m, [[1, 1], [0, 1]])


def test_wrong_indices():
    assert np.array_equal(wrong_indices(np.array([1, 2, 3]), np.array([1, 0, 3])), [1])
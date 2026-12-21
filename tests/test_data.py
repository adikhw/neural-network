import gzip

import numpy as np

from nn.data import load_images, load_labels


def test_load_images(tmp_path):
    path = tmp_path / "images.gz"
    with gzip.open(path, "wb") as f:
        f.write(bytes(16) + bytes([255] * 784 * 2))
    images = load_images(path)
    assert images.shape == (2, 784)
    assert images.max() == 1.0


def test_load_labels(tmp_path):
    path = tmp_path / "labels.gz"
    with gzip.open(path, "wb") as f:
        f.write(bytes(8) + bytes([3, 7]))
    assert np.array_equal(load_labels(path), [3, 7])
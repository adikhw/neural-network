import numpy as np

from nn.preprocess import preprocess


def test_blank_image():
    out = preprocess(np.zeros((280, 280)))
    assert out.shape == (1, 784)
    assert out.sum() == 0


def test_corner_drawing_gets_centered():
    img = np.zeros((280, 280))
    img[10:110, 10:60] = 1
    out = preprocess(img).reshape(28, 28)
    ys, xs = np.indices(out.shape)
    assert abs((ys * out).sum() / out.sum() - 13.5) <= 1
    assert abs((xs * out).sum() / out.sum() - 13.5) <= 1

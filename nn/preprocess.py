import numpy as np


def preprocess(img):
    if img.sum() == 0:
        return np.zeros((1, 784))

    rows, cols = np.nonzero(img)
    crop = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    scale = 20 / max(crop.shape)
    new_h = max(1, round(crop.shape[0] * scale))
    new_w = max(1, round(crop.shape[1] * scale))

    ri = np.linspace(0, crop.shape[0] - 1, new_h * 4).astype(int)
    ci = np.linspace(0, crop.shape[1] - 1, new_w * 4).astype(int)
    small = crop[np.ix_(ri, ci)].reshape(new_h, 4, new_w, 4).mean(axis=(1, 3))

    canvas = np.zeros((28, 28))
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small

    ys, xs = np.indices(canvas.shape)
    cy = (ys * canvas).sum() / canvas.sum()
    cx = (xs * canvas).sum() / canvas.sum()
    shift_y = round(13.5 - cy)
    shift_x = round(13.5 - cx)
    shift_y = max(-top, min(28 - top - new_h, shift_y))
    shift_x = max(-left, min(28 - left - new_w, shift_x))

    canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))
    return canvas.reshape(1, 784)

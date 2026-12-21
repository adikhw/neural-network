import numpy as np

def accuracy(net, X, labels):
    return float(np.mean(net.predict(X) == labels))

def confusion_matrix(y_true, y_pred, n = 10):
    m = np.zeros((n,n), dtype=int)
    for (t, p) in zip(y_true, y_pred):
        m[t, p] = m[t,p] + 1
    return m

def wrong_indices(y_true, y_pred):
    return np.flatnonzero(y_true != y_pred)
import numpy as np
import matplotlib.pyplot as plt

def plot_boundary_line(neuron, X, y, step, loss):
    plt.clf()
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="coolwarm", s=120)

    w1 = neuron.w[0, 0]
    w2 = neuron.w[1, 0]
    b = neuron.b[0, 0]    

    if np.abs(w2) > 1e-9:
        xs = np.linspace(-0.5, 1.5, 50)
        ys = -(w1 * xs + b) / w2
    
        plt.plot(xs, ys)
    
    plt.xlim(-0.5, 1.5)
    plt.ylim(-0.5, 1.5)
    plt.title(f"step {step}  loss {loss:.3f}")
    plt.pause(0.05)
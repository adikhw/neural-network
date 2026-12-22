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


def plot_xor(net, X, labels, history):
    axis = np.linspace(-0.5, 1.5, 200)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    probs = net.forward(grid)
    zz = probs[:, 1].reshape(xx.shape)

    plt.clf()
    plt.subplot(1, 2, 1)
    plt.contourf(xx, yy, zz, levels=20, cmap="coolwarm")
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="coolwarm", edgecolors="black", s=120)
    plt.subplot(1, 2, 2)
    plt.plot(history)
    plt.pause(0.01)


def plot_samples(X, y):
    indices = np.random.choice(len(X), size=25, replace=False)
    for i in range(25):
        index = indices[i]
        plt.subplot(5, 5, i + 1)
        plt.imshow(X[index].reshape(28, 28), cmap="gray")
        plt.title(y[index])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def plot_dashboard(losses, train_acc, test_acc):
    plt.clf()

    plt.subplot(1, 2, 1)
    plt.plot(losses)
    plt.title("loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="train")
    plt.plot(test_acc, label="test")
    plt.title("accuracy")
    plt.legend()

    plt.suptitle(f"test acc {test_acc[-1]:.2%}")
    plt.pause(0.01)


def plot_weights(net):
    W = net.weights[0]
    for i in range(25):
        column = W[:, i]
        plt.subplot(5, 5, i + 1)
        limit = np.abs(column).max()
        plt.imshow(column.reshape(28, 28), cmap="RdBu", vmin=-limit, vmax=limit)
        plt.axis("off")


def plot_confusion(matrix):
    plt.imshow(matrix, cmap="Blues")
    for row in range(10):
        for col in range(10):
            plt.text(col, row, matrix[row, col], ha="center", va="center")
    plt.xlabel("predicted")
    plt.ylabel("actual")
    plt.colorbar()
    plt.tight_layout()


def plot_mistakes(X, y_true, y_pred, wrong):
    for i, index in enumerate(wrong[:25]):
        plt.subplot(5, 5, i + 1)
        plt.imshow(X[index].reshape(28, 28), cmap="gray")
        plt.title(f"{y_true[index]} -> {y_pred[index]}")
        plt.axis("off")
    plt.tight_layout()
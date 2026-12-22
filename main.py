from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn.canvas import run_canvas
from nn.data import load_mnist
from nn.metrics import accuracy, confusion_matrix, wrong_indices
from nn.network import Network
from nn.neuron import Neuron
from nn.train import one_hot, train
from nn.viz import (
    plot_boundary_line,
    plot_confusion,
    plot_dashboard,
    plot_mistakes,
    plot_samples,
    plot_weights,
    plot_xor,
)

def run_gate():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    choice = input("AND / OR: ").strip().lower()

    if choice == "and":
        y = np.array([[0], [0], [0], [1]], dtype=float)
    elif choice == "or":
        y = np.array([[0], [1], [1], [1]], dtype=float)
    else:
        print("Please type AND or OR")
        return

    neuron = Neuron(2)
    plt.ion()

    for step in range(500):
        loss = neuron.train_step(X, y, 1.0)
        if step % 20 == 0:
            print(f"Step {step} | Loss {loss:.3f}")
            plot_boundary_line(neuron, X, y, step, loss)

    print((neuron.forward(X) > 0.5).astype(int))
    plt.ioff()
    plt.show()


def run_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([0, 1, 1, 0])
    Y = one_hot(labels, 2)
    net = Network([2, 4, 2], "tanh")

    plt.ion()

    def on_epoch(epoch, history):
        if epoch % 50 == 0:
            plot_xor(net, X, labels, history)

    train(net, X, Y, 2000, 0.5, 4, on_epoch)

    print(net.predict(X))

    plt.ioff()
    plt.show()


def run_mnist():
    (X_train, y_train, X_test, y_test) = load_mnist()
    plot_samples(X_train, y_train)
    net = Network([784, 128, 10], "relu")

    train_accs = []
    test_accs = []
    plt.ion()

    def on_epoch(epoch, history):
        train_acc = accuracy(net, X_train[:10000], y_train[:10000])
        test_acc = accuracy(net, X_test, y_test)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        print(f"epoch {epoch}  loss {history[-1]:.4f}  train {train_acc:.2%}  test {test_acc:.2%}")
        plot_dashboard(history, train_accs, test_accs)

    train(net, X_train, one_hot(y_train, 10), 10, 0.1, 64, on_epoch)

    Path("models").mkdir(parents=True, exist_ok=True)
    net.save("models/mnist.npz")

    plt.ioff()
    plt.show()


def run_drawing():
    if not Path("models/mnist.npz").exists():
        print("Train the model first (menu 3)")
        return
    net = Network.load("models/mnist.npz")
    run_canvas(net)


def run_visuals():
    if not Path("models/mnist.npz").exists():
        print("Train the model first (menu 3)")
        return

    net = Network.load("models/mnist.npz")
    (_, _, X_test, y_test) = load_mnist()
    y_pred = net.predict(X_test)
    print(f"test accuracy: {accuracy(net, X_test, y_test):.2%}")

    plt.figure()
    plot_weights(net)
    plt.figure()
    plot_confusion(confusion_matrix(y_test, y_pred))
    plt.figure()
    plot_mistakes(X_test, y_test, y_pred, wrong_indices(y_test, y_pred))
    plt.show()


def main():
    menus = {
        "1": run_gate,
        "2": run_xor,
        "3": run_mnist,
        "4": run_drawing,
        "5": run_visuals,
    }

    while True:
        print()
        print("[1]. AND/OR")
        print("[2]. XOR")
        print("[3]. Training MNIST")
        print("[4]. Canvas")
        print("[5]. Visual")
        print("[0]. Exit")

        choice = input("Choice: ").strip()

        if choice == "0":
            break

        if choice not in menus:
            print("Option not available")
        else:
            menus[choice]()


if __name__ == "__main__":
    main()

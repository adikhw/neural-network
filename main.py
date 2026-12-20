import matplotlib.pyplot as plt
import numpy as np

from nn.network import Network
from nn.neuron import Neuron
from nn.train import one_hot, train
from nn.viz import plot_boundary_line, plot_xor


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


def main():
    menus = {
        "1": run_gate,
        "2": run_xor,
        # "3": train_mnist,
        # "4": run_canvas,
        # "5": run_visual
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
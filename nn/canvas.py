import tkinter as tk

import numpy as np

from nn.preprocess import preprocess


def run_canvas(net):
    root = tk.Tk()
    screen = tk.Canvas(root, width=280, height=280, bg="black")
    screen.pack()
    panel = tk.Canvas(root, width=280, height=220, bg="white")
    panel.pack()

    img = np.zeros((280, 280))

    def on_draw(event):
        x = event.x
        y = event.y
        screen.create_oval(
            x - 10, y - 10, x + 10, y + 10, fill="white", outline="white"
        )
        img[max(0, y - 10):max(0, y + 10), max(0, x - 10):max(0, x + 10)] = 1

    def on_release(event):
        probs = net.forward(preprocess(img))[0]
        best = probs.argmax()
        panel.delete("all")
        for digit in range(10):
            top = digit * 21 + 5
            width = probs[digit] * 230
            panel.create_text(15, top + 8, text=str(digit))
            color = "blue" if digit == best else "gray"
            panel.create_rectangle(30, top, 30 + width, top + 16, fill=color)

    def on_clear():
        screen.delete("all")
        panel.delete("all")
        img[:] = 0

    screen.bind("<B1-Motion>", on_draw)
    screen.bind("<ButtonRelease-1>", on_release)
    tk.Button(root, text="Clear", command=on_clear).pack()

    root.mainloop()

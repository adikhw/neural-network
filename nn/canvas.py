import tkinter as tk

import numpy as np

from nn.preprocess import preprocess

SIZE = 420
RADIUS = 15
BG = "#0a0a0a"
CARD = "#141414"
TRACK = "#262626"
MUTED = "#737373"
ACCENT = "#f5f5f5"
FONT = "Helvetica"


def mix(color_a, color_b, t):
    a = [int(color_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(color_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def run_canvas(net):
    root = tk.Tk()
    root.title("Digit Recognizer")
    root.configure(bg=BG, padx=16, pady=16)
    root.resizable(False, False)

    def make_canvas(width, height, color, **grid):
        widget = tk.Canvas(root, width=width, height=height, bg=color, highlightthickness=0)
        widget.grid(padx=6, pady=6, **grid)
        return widget

    screen = make_canvas(SIZE, SIZE, "black", row=0, column=0)
    screen.configure(cursor="crosshair")
    brain = make_canvas(SIZE, 180, CARD, row=1, column=0)
    panel = make_canvas(320, SIZE + 192, CARD, row=0, column=1, rowspan=2)

    img = np.zeros((SIZE, SIZE))
    yy, xx = np.ogrid[:SIZE, :SIZE]
    last = None
    pending = False

   
    panel.create_text(160, 24, text="PREDICTION", fill=MUTED, font=(FONT, 11, "bold"))
    big = panel.create_text(160, 115, text="?", fill=ACCENT, font=(FONT, 110, "bold"))
    sure = panel.create_text(160, 205, text="draw a digit", fill=MUTED, font=(FONT, 13))
    bars, labels = [], []
    for digit in range(10):
        y = 240 + digit * 34
        labels.append(panel.create_text(24, y + 9, text=str(digit), fill=MUTED, font=(FONT, 13, "bold")))
        panel.create_rectangle(44, y, 244, y + 18, fill=TRACK, width=0)
        bar = panel.create_rectangle(44, y, 44, y + 18, fill=MUTED, width=0)
        percent = panel.create_text(308, y + 9, anchor="e", fill=MUTED, font=(FONT, 10))
        bars.append((bar, percent, y))

    
    brain.create_text(80, 16, text="MODEL INPUT 28x28", fill=MUTED, font=(FONT, 9, "bold"))
    brain.create_text(290, 16, text="128 HIDDEN NEURONS", fill=MUTED, font=(FONT, 9, "bold"))
    pixels = [
        brain.create_rectangle(10 + c * 5, 30 + r * 5, 15 + c * 5, 35 + r * 5, fill="black", width=0)
        for r in range(28)
        for c in range(28)
    ]
    neurons = [
        brain.create_rectangle(170 + c * 15, 40 + r * 15, 183 + c * 15, 53 + r * 15, fill=TRACK, width=0)
        for r in range(8)
        for c in range(16)
    ]

    def update():
        nonlocal pending
        pending = False
        if img.sum() == 0:
            return

        x = preprocess(img)
        probs = net.forward(x)[0]
        best = int(probs.argmax())

        panel.itemconfig(big, text=str(best))
        panel.itemconfig(sure, text=f"{probs[best]:.1%} confident")
        for digit, (bar, percent, y) in enumerate(bars):
            color = ACCENT if digit == best else MUTED
            panel.coords(bar, 44, y, 44 + probs[digit] * 200, y + 18)
            panel.itemconfig(bar, fill=color)
            panel.itemconfig(labels[digit], fill=color)
            panel.itemconfig(percent, text=f"{probs[digit]:.1%}", fill=color)

        for item, value in zip(pixels, np.clip(x[0], 0, 1)):
            brain.itemconfig(item, fill=mix("#000000", "#ffffff", value))

        hidden = np.maximum(x @ net.weights[0] + net.biases[0], 0)[0]
        strength = hidden / max(hidden.max(), 1e-9)
        for item, value in zip(neurons, strength):
            brain.itemconfig(item, fill=mix(TRACK, ACCENT, value))

    def schedule():
        nonlocal pending
        if not pending:
            pending = True
            root.after(50, update)

    def stamp(x, y):
        img[(xx - x) ** 2 + (yy - y) ** 2 <= RADIUS ** 2] = 1

    def on_press(event):
        nonlocal last
        last = (event.x, event.y)
        r = RADIUS
        screen.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="white", width=0)
        stamp(event.x, event.y)
        schedule()

    def on_draw(event):
        nonlocal last
        x0, y0 = last
        screen.create_line(x0, y0, event.x, event.y, fill="white", width=RADIUS * 2, capstyle="round")
        steps = max(abs(event.x - x0), abs(event.y - y0)) // 4 + 1
        for t in np.linspace(0, 1, steps + 1):
            stamp(x0 + (event.x - x0) * t, y0 + (event.y - y0) * t)
        last = (event.x, event.y)
        schedule()

    def on_clear(event=None):
        screen.delete("all")
        img[:] = 0
        panel.itemconfig(big, text="?")
        panel.itemconfig(sure, text="draw a digit")
        for digit, (bar, percent, y) in enumerate(bars):
            panel.coords(bar, 44, y, 44, y + 18)
            panel.itemconfig(labels[digit], fill=MUTED)
            panel.itemconfig(percent, text="")
        for item in pixels:
            brain.itemconfig(item, fill="black")
        for item in neurons:
            brain.itemconfig(item, fill=TRACK)

    screen.bind("<ButtonPress-1>", on_press)
    screen.bind("<B1-Motion>", on_draw)
    screen.bind("<Button-3>", on_clear)
    root.bind("c", on_clear)
    root.bind("<Escape>", lambda event: root.destroy())

    tk.Label(
        root, text="C / right click: clear    Esc: close", bg=BG, fg=MUTED, font=(FONT, 10)
    ).grid(row=2, column=0, columnspan=2)

    root.mainloop()

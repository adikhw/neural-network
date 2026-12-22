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
GRAYS = [f"#{v:02x}{v:02x}{v:02x}" for v in range(256)]


def mix(color_a, color_b, t):
    a = [int(color_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(color_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def run_canvas(net):
    root = tk.Tk()
    root.title("Digit Recognizer")
    root.configure(bg=BG, padx=12, pady=12)
    root.resizable(False, False)

    def make_canvas(width, height, color, **grid):
        widget = tk.Canvas(root, width=width, height=height, bg=color, highlightthickness=0)
        widget.grid(padx=5, pady=5, **grid)
        return widget

    screen = make_canvas(SIZE, SIZE, "black", row=0, column=0)
    screen.configure(cursor="crosshair")
    chart = make_canvas(SIZE, 160, CARD, row=1, column=0)
    graph = make_canvas(520, SIZE, CARD, row=0, column=1)
    detail = make_canvas(520, 160, CARD, row=1, column=1)

    img = np.zeros((SIZE, SIZE))
    yy, xx = np.ogrid[:SIZE, :SIZE]
    last = None
    pending = False
    history = []
    hovered = None

    def title(widget, x, text):
        return widget.create_text(x, 12, text=text, fill=MUTED, font=(FONT, 9, "bold"))

    def picture(widget, x, y):
        holder = widget.create_image(x, y, anchor="nw")
        keep = []

        def show(values):
            small = tk.PhotoImage(master=root, width=28, height=28)
            rows = values.reshape(28, 28)
            small.put(" ".join("{" + " ".join(GRAYS[int(v)] for v in row) + "}" for row in rows))
            keep[:] = [small.zoom(5)]
            widget.itemconfig(holder, image=keep[0])

        show(np.zeros(784))
        return show

    title(graph, 80, "INPUT")
    title(graph, 275, "HIDDEN (hover me)")
    title(graph, 455, "OUTPUT")
    links = graph.create_line(0, 0, 0, 0, state="hidden")
    show_input = picture(graph, 10, 140)
    spots = [(250 + (i % 4) * 17, 35 + (i // 4) * 11.8 + (i % 2) * 4) for i in range(128)]
    nodes = [graph.create_oval(x - 4, y - 4, x + 4, y + 4, fill=TRACK, width=0) for x, y in spots]
    outputs, numbers, percents = [], [], []
    for digit in range(10):
        y = 40 + digit * 40
        outputs.append(graph.create_oval(420, y - 14, 448, y + 14, fill=TRACK, width=0))
        numbers.append(graph.create_text(434, y, text=str(digit), fill=ACCENT, font=(FONT, 13, "bold")))
        percents.append(graph.create_text(508, y, anchor="e", fill=MUTED, font=(FONT, 10)))

    title(detail, 90, "MODEL INPUT")
    title(detail, 260, "WHY THIS DIGIT?")
    neuron_title = title(detail, 430, "NEURON WEIGHTS")
    show_model = picture(detail, 20, 20)
    show_why = picture(detail, 190, 20)
    show_neuron = picture(detail, 360, 20)

    def draw_chart():
        chart.delete("all")
        title(chart, 110, "CONFIDENCE PER STROKE")
        if not history:
            return
        best = history[-1].argmax()
        chart.create_text(390, 14, text=str(best), fill=ACCENT, font=(FONT, 18, "bold"))
        step = 390 / max(len(history) - 1, 1)
        points, previous = [], None
        for i, probs in enumerate(history):
            x = 15 + i * step
            points += [x, 145 - probs[best] * 100]
            guess = probs.argmax()
            if guess != previous:
                chart.create_text(x, 33, text=str(guess), fill=MUTED, font=(FONT, 10))
                previous = guess
        if len(history) > 1:
            chart.create_line(points, fill=ACCENT, width=2)

    def update():
        nonlocal pending
        pending = False
        if img.sum() == 0:
            return

        x = preprocess(img)
        probs = net.forward(x)[0]
        best = int(probs.argmax())
        w1, w2 = net.weights[0], net.weights[1]
        hidden = np.maximum(x @ w1 + net.biases[0], 0)[0]

        show_input(x[0] * 255)
        show_model(x[0] * 255)

        heat = (w1 @ ((hidden > 0) * w2[:, best])) * x[0]
        heat /= max(np.abs(heat).max(), 1e-9)
        show_why(np.where(x[0] > 0.05, 110 + heat * 145, 0))

        strength = hidden / max(hidden.max(), 1e-9)
        for node, value in zip(nodes, strength):
            graph.itemconfig(node, fill=mix(TRACK, ACCENT, value))
        for digit in range(10):
            graph.itemconfig(outputs[digit], fill=mix(TRACK, ACCENT, probs[digit]))
            graph.itemconfig(numbers[digit], fill="black" if probs[digit] > 0.5 else ACCENT)
            color = ACCENT if digit == best else MUTED
            graph.itemconfig(percents[digit], text=f"{probs[digit]:.1%}", fill=color)

        # only the strongest paths to the winning digit
        graph.delete("link")
        support = hidden * w2[:, best]
        top = [n for n in support.argsort()[-12:] if support[n] > 0]
        for n in top:
            level = support[n] / support[top].max()
            color = mix(CARD, ACCENT, 0.2 + 0.8 * level)
            row, col = divmod(int((x[0] * w1[:, n]).argmax()), 28)
            nx, ny = spots[n]
            graph.create_line(12 + col * 5, 142 + row * 5, nx, ny, fill=color, tags="link")
            graph.create_line(nx, ny, 420, 40 + best * 40, fill=color, width=1 + 2 * level, tags="link")
        graph.tag_lower("link", links)

        history.append(probs)
        draw_chart()

    def on_hover(event):
        nonlocal hovered
        distance = [(event.x - x) ** 2 + (event.y - y) ** 2 for x, y in spots]
        n = int(np.argmin(distance))
        if distance[n] > 60 or n == hovered:
            return
        hovered = n
        weights = net.weights[0][:, n]
        show_neuron(128 + 127 * weights / max(np.abs(weights).max(), 1e-9))
        detail.itemconfig(neuron_title, text=f"NEURON #{n} WEIGHTS")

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
        history.clear()
        draw_chart()
        graph.delete("link")
        for node in nodes + outputs:
            graph.itemconfig(node, fill=TRACK)
        for item in numbers:
            graph.itemconfig(item, fill=ACCENT)
        for item in percents:
            graph.itemconfig(item, text="")
        for show in (show_input, show_model, show_why):
            show(np.zeros(784))

    draw_chart()
    graph.bind("<Motion>", on_hover)
    screen.bind("<ButtonPress-1>", on_press)
    screen.bind("<B1-Motion>", on_draw)
    screen.bind("<Button-3>", on_clear)
    root.bind("c", on_clear)
    root.bind("<Escape>", lambda event: root.destroy())

    tk.Label(
        root, text="C / right click: clear    Esc: close", bg=BG, fg=MUTED, font=(FONT, 10)
    ).grid(row=2, column=0, columnspan=2)

    root.mainloop()
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

data = np.load("doodles_15.npz")
pictures, labels = data["pictures"], data["labels"]

x = pictures.reshape(len(pictures), -1)/ 255
x1, x2, y1, y2 = train_test_split(x, labels, test_size=0.2)

model = MLPClassifier(hidden_layer_sizes=(128,),max_iter=15)
model.fit(x1, y1)

root = tk.Tk()
root.title("Doodle Guesser")
root.geometry("600x500")

canvas = tk.Canvas(root, bg="blue")
canvas.pack()

strokes = []

def start(e):
    strokes.append([(e.x, e.y)])

def draw(e):
    if strokes:
        p = strokes[-1]
        canvas.create_line(*p[-1], e.x, e.y, width = 7)
        p.append((e.x, e.y))
def guess():
    if not strokes:
        return

    img = Image.new("L", (256, 256))
    d = ImageDraw.Draw(img)

    for s in strokes:
        d.line(s, fill = 255, width = 14)

    img = img.resize((28,28))
    result = model.predict_proba(
        [np.array(img).flatten() / 255])[0]

    i = result.argmax()
    label.config(text=f"{model.classes_[i]} ({result[i]:.0%})")

def clear():
    canvas.delte("all")
    strokes.clear()
    label.config(text="Draw Again!")

canvas.bind("<Button-1>", start)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", lambda e: guess())

label = tk.Label(root, text="Draw Something!").pack()

tk.Button(root, text="Clear", command=clear).pack()

root .mainloop()
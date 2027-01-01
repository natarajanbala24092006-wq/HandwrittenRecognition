"""CodeAlpha Task 3: Handwritten digit recognition with a CNN (MNIST)."""
import gzip
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"

def load(name, offset):
    path = os.path.join("data", name)
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)

def images(name):
    return load(name, 16).reshape(-1, 28, 28, 1).astype("float32") / 255.0

tf.keras.utils.set_random_seed(42)
x_train = images("train-images-idx3-ubyte.gz")
y_train = load("train-labels-idx1-ubyte.gz", 8)
x_test = images("t10k-images-idx3-ubyte.gz")
y_test = load("t10k-labels-idx1-ubyte.gz", 8)

layers = tf.keras.layers
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(x_train, y_train, batch_size=128, epochs=8,
                    validation_split=0.1, verbose=2)

pred = model.predict(x_test, verbose=0).argmax(axis=1)
report = f"Test accuracy: {(pred == y_test).mean():.4f}\n\n" + classification_report(y_test, pred, digits=3)
print(report)
with open("results.txt", "w") as f:
    f.write(report)

plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend()
plt.savefig("training_accuracy.png", dpi=150); plt.close()

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.savefig("confusion_matrix.png", dpi=150); plt.close()

fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for ax, img, p, t in zip(axes.flat, x_test, pred, y_test):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"pred {p} / true {t}")
    ax.axis("off")
plt.savefig("sample_predictions.png", dpi=150); plt.close()

model.save("digit_model.keras")

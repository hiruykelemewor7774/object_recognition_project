"""A small Convolutional Neural Network (TensorFlow / Keras) for 32x32 RGB images."""
import json
import logging

import numpy as np
from sklearn.model_selection import train_test_split

from . import config

logger = logging.getLogger(__name__)


def set_global_seed(seed=config.RANDOM_SEED):
    """Seed Python, NumPy and TensorFlow so runs are repeatable."""
    import random
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_cnn(num_classes=len(config.CLASS_NAMES), input_shape=(32, 32, 3)):
    """Input -> [Conv-ReLU -> MaxPool] x3 -> Flatten -> Dense -> Dropout -> Softmax."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        keras.Input(shape=input_shape),                      # input layer
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                         # 32x32 -> 16x16
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                         # 16x16 -> 8x8
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),                         # 8x8 -> 4x4
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),                                 # regularisation
        layers.Dense(num_classes, activation="softmax"),     # class probabilities
    ], name="simple_cnn")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(x_train, y_train, epochs=config.CNN_EPOCHS,
              batch_size=config.CNN_BATCH_SIZE, seed=config.RANDOM_SEED):
    """Train with a stratified validation split and early stopping."""
    from tensorflow import keras

    set_global_seed(seed)
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=config.CNN_VALIDATION_FRACTION,
        stratify=y_train, random_state=seed,
    )
    model = build_cnn()
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    history = model.fit(
        x_fit, y_fit,
        validation_data=(x_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early_stop], verbose=2,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    return model, history_dict, {"n_fit": int(len(y_fit)), "n_val": int(len(y_val))}


def predict_classes(model, x):
    return np.argmax(model.predict(x, verbose=0), axis=1)


def save_history(history, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


def model_summary_text(model):
    lines = []
    model.summary(print_fn=lines.append)
    return "\n".join(lines)


def draw_cnn_architecture(model, save_path, show=False):
    """Draw the network as a row of boxes (no Graphviz needed)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    boxes = [("Input", f"{tuple(model.input_shape[1:])}", "#d9e7f5")]
    for layer in model.layers:
        name = layer.__class__.__name__
        shape = tuple(layer.output.shape[1:])
        if name == "Conv2D":
            boxes.append((f"Conv2D\n{layer.filters}@3x3", f"ReLU\n{shape}", "#f9d9a8"))
        elif name == "MaxPooling2D":
            boxes.append(("MaxPool\n2x2", f"{shape}", "#c8e6c9"))
        elif name == "Flatten":
            boxes.append(("Flatten", f"{shape}", "#e1d5f0"))
        elif name == "Dense":
            act = layer.activation.__name__
            boxes.append((f"Dense\n{layer.units}", f"{act}\n{shape}", "#f5c6c6"))
        elif name == "Dropout":
            boxes.append((f"Dropout\n{layer.rate}", "train only", "#eeeeee"))
        else:
            boxes.append((name, f"{shape}", "#eeeeee"))

    n = len(boxes)
    fig, ax = plt.subplots(figsize=(1.75 * n, 2.6))
    ax.set_xlim(0, n)
    ax.set_ylim(0.4, 1.9)
    ax.axis("off")
    for i, (title, sub, color) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((i + 0.08, 0.5), 0.84, 1.0,
                                    boxstyle="round,pad=0.02", fc=color, ec="#444"))
        ax.text(i + 0.5, 1.18, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(i + 0.5, 0.82, sub, ha="center", va="center", fontsize=7.5)
        if i < n - 1:
            ax.annotate("", xy=(i + 1.08, 1.0), xytext=(i + 0.92, 1.0),
                        arrowprops=dict(arrowstyle="->", color="#444"))
    ax.set_title("CNN architecture used in this project", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
"""Model evaluation: metrics, reports, confusion matrices and result plots."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from . import config


def _finish(fig, save_path, show):
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def compute_metrics(y_true, y_pred):
    """Accuracy plus macro-averaged precision / recall / F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }


def save_classification_report(y_true, y_pred, path, class_names=config.CLASS_NAMES):
    text = classification_report(y_true, y_pred, target_names=class_names, digits=4,
                                 zero_division=0)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def plot_confusion_matrix(y_true, y_pred, title, save_path,
                          class_names=config.CLASS_NAMES, show=False):
    """Left: raw counts. Right: each row divided by its total (recall per class)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Counts")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Row-normalised (fraction of true class)")
    for ax in axes:
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        plt.setp(ax.get_yticklabels(), rotation=0)
    fig.suptitle(title, fontsize=13)
    _finish(fig, save_path, show)
    # also keep the raw numbers next to the picture (rows = true, columns = predicted)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        str(save_path).rsplit(".", 1)[0] + ".csv")
    return cm


def plot_training_history(history, save_dir, show=False):
    """Two files: accuracy curves and loss curves (train vs validation)."""
    epochs = range(1, len(history["loss"]) + 1)
    for key, label, fname in [("accuracy", "Accuracy", "cnn_accuracy_curve.png"),
                              ("loss", "Loss", "cnn_loss_curve.png")]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(epochs, history[key], "o-", label=f"Training {key}")
        ax.plot(epochs, history[f"val_{key}"], "s-", label=f"Validation {key}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"CNN training vs validation {key}")
        ax.grid(alpha=0.3)
        ax.legend()
        _finish(fig, f"{save_dir}/{fname}", show)


def plot_model_comparison(results_df, save_path, show=False):
    """Grouped bar chart: one group per metric, one bar per model."""
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    width = 0.8 / len(results_df)
    x = np.arange(len(metrics))
    for i, (model_name, row) in enumerate(results_df.iterrows()):
        bars = ax.bar(x + i * width, [row[m] for m in metrics], width, label=model_name)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x + width * (len(results_df) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"])
    ax.set_ylim(0, 1.08)
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    _finish(fig, save_path, show)


def plot_ablation(ablation_df, save_path, show=False):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.barh(ablation_df.index, ablation_df["accuracy"], color="#4c78a8")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test accuracy (SVM, C=10)")
    ax.set_title("Effect of the feature pipeline on SVM accuracy")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    _finish(fig, save_path, show)


def plot_sample_predictions(images_rgb, y_true, y_pred, title, save_path,
                            class_names=config.CLASS_NAMES, n=12, seed=config.RANDOM_SEED,
                            show=False):
    """Random test images with the true and predicted label (green = correct)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y_true), size=min(n, len(y_true)), replace=False)
    cols = 6
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.5 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), idx):
        ax.imshow(images_rgb[i])
        ok = y_true[i] == y_pred[i]
        ax.set_title(f"True: {class_names[y_true[i]]}\nPred: {class_names[y_pred[i]]}",
                     fontsize=8, color="green" if ok else "red")
    fig.suptitle(title, fontsize=12)
    _finish(fig, save_path, show)


def save_results(results, path_json, path_csv):
    """results: {model_name: metrics dict}. Writes JSON and CSV, returns a DataFrame."""
    with open(path_json, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    df = pd.DataFrame(results).T
    df.index.name = "model"
    df.to_csv(path_csv, float_format="%.4f")
    return df
"""Figures for the dataset, preprocessing steps, edge detectors and HOG."""
import matplotlib.pyplot as plt
import numpy as np

from . import config
from .edge_detection import apply_all_edge_detectors
from .feature_extraction import extract_hog
from .preprocessing import reduce_noise, resize_image, to_grayscale


def _finish(fig, save_path, show):
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _show(ax, image, title):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(image)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def first_index_per_class(y):
    """Index of the EXAMPLE_OFFSET-th image of each class (figures always use the same samples)."""
    return [int(np.where(y == c)[0][config.EXAMPLE_OFFSET]) for c in range(len(config.CLASS_NAMES))]


def plot_dataset_samples(x, y, save_path, per_class=6, show=False):
    names = config.CLASS_NAMES
    fig, axes = plt.subplots(len(names), per_class, figsize=(1.7 * per_class, 1.9 * len(names)))
    for c, name in enumerate(names):
        idx = np.where(y == c)[0][:per_class]
        for j, i in enumerate(idx):
            _show(axes[c, j], x[i], name if j == 0 else "")
    fig.suptitle("CIFAR-10 subset: sample images (original 32x32 RGB)", fontsize=12)
    _finish(fig, save_path, show)


def plot_rgb_vs_gray(x, y, save_path, show=False):
    idx = first_index_per_class(y)
    fig, axes = plt.subplots(2, len(idx), figsize=(3.2 * len(idx), 6.4))
    for j, i in enumerate(idx):
        rgb = resize_image(x[i])
        _show(axes[0, j], rgb, f"RGB - {config.CLASS_NAMES[y[i]]}")
        _show(axes[1, j], to_grayscale(rgb), "Grayscale")
    fig.suptitle("Original RGB versus grayscale (64x64)", fontsize=12)
    _finish(fig, save_path, show)


def plot_blur_comparison(x, y, save_path, show=False):
    idx = first_index_per_class(y)
    fig, axes = plt.subplots(2, len(idx), figsize=(3.2 * len(idx), 6.4))
    for j, i in enumerate(idx):
        gray = to_grayscale(resize_image(x[i]))
        _show(axes[0, j], gray, f"Grayscale - {config.CLASS_NAMES[y[i]]}")
        _show(axes[1, j], reduce_noise(gray), "After Gaussian blur (5x5, sigma=1)")
    fig.suptitle("Noise reduction: before and after Gaussian blur", fontsize=12)
    _finish(fig, save_path, show)


def plot_edge_comparison(image_rgb, title, save_path, show=False):
    """The six-panel Lab 9 figure for ONE image."""
    results = apply_all_edge_detectors(image_rgb)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    for ax, (name, img) in zip(axes.ravel(), results.items()):
        _show(ax, img, name)
    fig.suptitle(title, fontsize=13)
    _finish(fig, save_path, show)
    return results


def plot_edge_gallery(x, y, save_path, show=False):
    """3 classes x 6 stages in one big figure."""
    idx = first_index_per_class(y)
    fig, axes = plt.subplots(len(idx), 6, figsize=(15, 2.7 * len(idx)))
    for r, i in enumerate(idx):
        for c, (name, img) in enumerate(apply_all_edge_detectors(x[i]).items()):
            _show(axes[r, c], img, name if r == 0 else "")
        axes[r, 0].text(-0.08, 0.5, config.CLASS_NAMES[y[i]], transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=11, weight="bold")
    fig.suptitle("Edge detection results for one image of each class", fontsize=13)
    _finish(fig, save_path, show)


def plot_hog_visualization(x, y, save_path, show=False):
    from skimage import exposure
    idx = first_index_per_class(y)
    fig, axes = plt.subplots(2, len(idx), figsize=(3.4 * len(idx), 6.8))
    for j, i in enumerate(idx):
        gray = reduce_noise(to_grayscale(resize_image(x[i])))
        features, hog_image = extract_hog(gray, visualize=True)
        hog_image = exposure.rescale_intensity(hog_image, in_range=(0, hog_image.max() or 1))
        _show(axes[0, j], gray, f"Input - {config.CLASS_NAMES[y[i]]}")
        axes[1, j].imshow(hog_image, cmap="gray")
        axes[1, j].set_title(f"HOG ({len(features)} features)", fontsize=9)
        axes[1, j].axis("off")
    fig.suptitle("Histogram of Oriented Gradients (HOG) visualisation", fontsize=12)
    _finish(fig, save_path, show)


def plot_preprocessing_pipeline(x, y, save_path, show=False):
    """Before/after strip: original 32x32 -> resized 64x64 -> gray -> blur."""
    idx = first_index_per_class(y)
    fig, axes = plt.subplots(len(idx), 4, figsize=(10, 2.7 * len(idx)))
    for r, i in enumerate(idx):
        resized = resize_image(x[i])
        gray = to_grayscale(resized)
        blur = reduce_noise(gray)
        _show(axes[r, 0], x[i], "Original 32x32" if r == 0 else "")
        _show(axes[r, 1], resized, "Resized 64x64" if r == 0 else "")
        _show(axes[r, 2], gray, "Grayscale" if r == 0 else "")
        _show(axes[r, 3], blur, "Gaussian blur" if r == 0 else "")
    fig.suptitle("Preprocessing pipeline: before and after each step", fontsize=12)
    _finish(fig, save_path, show)
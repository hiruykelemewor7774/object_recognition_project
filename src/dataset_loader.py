"""Load a small three-class subset of CIFAR-10 (airplane, automobile, bird).

Two sources are supported:
  * "keras"  - downloads the official CIFAR-10 archive (~170 MB, first run only).
  * "folder" - reads PNG/JPG files from data/cifar10_images/{train,test}/<class>/
  * "auto"   - uses the folder if it exists, otherwise Keras (default).
"""
import logging
from pathlib import Path

import cv2
import numpy as np

from . import config

logger = logging.getLogger(__name__)


def _sample_indices(labels, per_class, rng):
    """Pick `per_class` random indices for every class (reproducible)."""
    chosen = []
    for class_id in range(len(config.CLASS_NAMES)):
        class_idx = np.where(labels == class_id)[0]
        if len(class_idx) < per_class:
            raise ValueError(
                f"Requested {per_class} images of class {class_id} but only "
                f"{len(class_idx)} are available."
            )
        chosen.append(rng.choice(class_idx, size=per_class, replace=False))
    chosen = np.concatenate(chosen)
    return rng.permutation(chosen)  # shuffle so classes are mixed


def _load_from_keras(train_per_class, test_per_class, rng):
    try:
        from tensorflow.keras.datasets import cifar10  # imported lazily
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("TensorFlow is required for source='keras'.") from exc

    logger.info("Loading CIFAR-10 through Keras (downloads ~170 MB on first run)...")
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    y_train, y_test = y_train.ravel(), y_test.ravel()

    # Keep only classes 0,1,2 (airplane, automobile, bird)
    train_keep = np.where(y_train < len(config.CLASS_NAMES))[0]
    test_keep = np.where(y_test < len(config.CLASS_NAMES))[0]
    x_train, y_train = x_train[train_keep], y_train[train_keep]
    x_test, y_test = x_test[test_keep], y_test[test_keep]

    tr = _sample_indices(y_train, train_per_class, rng)
    te = _sample_indices(y_test, test_per_class, rng)
    return x_train[tr], y_train[tr], x_test[te], y_test[te]


def _read_folder_split(split_dir, per_class, rng):
    images, labels = [], []
    for class_id, name in enumerate(config.CLASS_NAMES):
        files = sorted(
            p for p in (Path(split_dir) / name).glob("*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        if len(files) < per_class:
            raise FileNotFoundError(
                f"Found {len(files)} images in {Path(split_dir) / name}, "
                f"need {per_class}."
            )
        for idx in rng.permutation(len(files))[:per_class]:
            bgr = cv2.imread(str(files[idx]))  # OpenCV reads BGR
            if bgr is None:
                raise IOError(f"Could not read image file {files[idx]}")
            if bgr.shape[:2] != (32, 32):
                bgr = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            labels.append(class_id)
    images = np.stack(images).astype(np.uint8)
    labels = np.array(labels, dtype=np.int64)
    order = rng.permutation(len(labels))
    return images[order], labels[order]


def _load_from_folder(root, train_per_class, test_per_class, rng):
    logger.info("Loading CIFAR-10 images from folder: %s", root)
    x_train, y_train = _read_folder_split(Path(root) / "train", train_per_class, rng)
    x_test, y_test = _read_folder_split(Path(root) / "test", test_per_class, rng)
    return x_train, y_train, x_test, y_test


def load_cifar10_subset(
    train_per_class=config.TRAIN_PER_CLASS,
    test_per_class=config.TEST_PER_CLASS,
    seed=config.RANDOM_SEED,
    source="auto",
    folder=config.LOCAL_IMAGE_DIR,
):
    """Return x_train, y_train, x_test, y_test (uint8 RGB, 32x32x3; int labels)."""
    rng = np.random.default_rng(seed)
    if source == "auto":
        source = "folder" if Path(folder).is_dir() else "keras"
        logger.info("Dataset source (auto) -> %s", source)
    if source == "folder":
        return _load_from_folder(folder, train_per_class, test_per_class, rng)
    if source == "keras":
        return _load_from_keras(train_per_class, test_per_class, rng)
    raise ValueError(f"Unknown source '{source}' (use auto, keras or folder).")


def inspect_dataset(x_train, y_train, x_test, y_test):
    """Print and return basic facts about the arrays (the 'image inspection' step)."""
    info = {
        "train_shape": tuple(x_train.shape),
        "test_shape": tuple(x_test.shape),
        "dtype": str(x_train.dtype),
        "pixel_min": int(x_train.min()),
        "pixel_max": int(x_train.max()),
        "pixel_mean": float(round(x_train.mean(), 2)),
        "train_class_counts": {
            n: int((y_train == i).sum()) for i, n in enumerate(config.CLASS_NAMES)
        },
        "test_class_counts": {
            n: int((y_test == i).sum()) for i, n in enumerate(config.CLASS_NAMES)
        },
    }
    for key, value in info.items():
        logger.info("  %-20s %s", key, value)
    return info
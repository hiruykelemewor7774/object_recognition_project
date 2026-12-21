"""Central configuration: paths, class names and experiment settings.

Everything that a student might want to change lives in this one file.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
# Optional offline copy of CIFAR-10 stored as image files (see data/README.md)
LOCAL_IMAGE_DIR = DATA_DIR / "cifar10_images"


def get_paths(root=PROJECT_ROOT):
    """Return (and create) every output folder used by the project."""
    root = Path(root)
    paths = {
        "images": root / "outputs" / "images",
        "graphs": root / "outputs" / "graphs",
        "confusion": root / "outputs" / "confusion_matrices",
        "results": root / "outputs" / "results",
        "models": root / "models" / "saved_models",
    }
    for folder in paths.values():
        folder.mkdir(parents=True, exist_ok=True)
    return paths


# ---------------------------------------------------------------- dataset
# Original CIFAR-10 label ids: 0 = airplane, 1 = automobile, 2 = bird.
# Because we keep exactly these first three classes, our label ids are identical.
CLASS_NAMES = ["airplane", "automobile", "bird"]

TRAIN_PER_CLASS = 1500   # images per class used for training (max 5000)
TEST_PER_CLASS = 500     # images per class used for testing  (max 1000)
RANDOM_SEED = 42         # makes every run reproducible

EXAMPLE_OFFSET = 0       # figures show the n-th image of each class; change to see other examples

# ---------------------------------------------------------------- preprocessing
IMAGE_SIZE = 64          # CIFAR images (32x32) are enlarged to 64x64 for edge/HOG work
BLUR_KERNEL = 5          # Gaussian blur window (must be odd)
BLUR_SIGMA = 1.0

# ---------------------------------------------------------------- HOG
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# ---------------------------------------------------------------- models
CV_FOLDS = 3
SVM_C_GRID = [1, 10]
KNN_K_GRID = [3, 5, 7, 9]

CNN_EPOCHS = 20
CNN_BATCH_SIZE = 64
CNN_VALIDATION_FRACTION = 0.15
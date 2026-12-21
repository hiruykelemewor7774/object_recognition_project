"""Feature extraction with Histogram of Oriented Gradients (HOG)."""
import numpy as np
from skimage.feature import hog

from . import config
from .edge_detection import canny_batch


def extract_hog(gray_image, visualize=False):
    """HOG descriptor of ONE grayscale image (optionally with a picture of it)."""
    return hog(
        gray_image,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_PER_CELL,
        cells_per_block=config.HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=visualize,
        feature_vector=True,
    )


def extract_hog_batch(gray_images):
    """HOG descriptors for a batch -> float32 array (N, n_features)."""
    return np.stack([extract_hog(img) for img in gray_images]).astype(np.float32)


def extract_canny_hog_batch(blurred_images):
    """HOG computed on the *Canny edge map* (used in the ablation study)."""
    return extract_hog_batch(canny_batch(blurred_images))
"""Edge detectors: Canny, Sobel and Laplacian (all via OpenCV)."""
from collections import OrderedDict

import cv2
import numpy as np

from . import config
from .preprocessing import reduce_noise, resize_image, to_grayscale


def _scale_to_uint8(array):
    """Linearly stretch any float array to the 0-255 range."""
    array = np.abs(array)
    max_value = array.max()
    if max_value == 0:
        return np.zeros(array.shape, dtype=np.uint8)
    return (array / max_value * 255.0).astype(np.uint8)


def canny_edges(blurred_gray):
    """Canny with automatic thresholds from Otsu's method.

    Otsu finds the intensity that best separates dark from bright pixels.
    We use it as the HIGH threshold and half of it as the LOW threshold.
    (A median-based rule was tried first, but it missed edges on bright backgrounds.)
    """
    high, _ = cv2.threshold(blurred_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high = max(float(high), 20.0)          # guard against flat images
    return cv2.Canny(blurred_gray, 0.5 * high, high)


def sobel_edges(blurred_gray, ksize=3):
    """Sobel gradient magnitude  G = sqrt(Gx^2 + Gy^2), scaled to 0-255."""
    gx = cv2.Sobel(blurred_gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(blurred_gray, cv2.CV_64F, 0, 1, ksize=ksize)
    return _scale_to_uint8(np.sqrt(gx ** 2 + gy ** 2))


def laplacian_edges(blurred_gray, ksize=3):
    """Absolute Laplacian (second derivative) response, scaled to 0-255."""
    return _scale_to_uint8(cv2.Laplacian(blurred_gray, cv2.CV_64F, ksize=ksize))


def apply_all_edge_detectors(image_rgb, size=config.IMAGE_SIZE):
    """Return the six images of the Lab 9 comparison, in display order."""
    resized = resize_image(image_rgb, size)
    gray = to_grayscale(resized)
    blurred = reduce_noise(gray)
    results = OrderedDict()
    results["1. Original (RGB)"] = resized
    results["2. Grayscale"] = gray
    results["3. Gaussian blur"] = blurred
    results["4. Canny"] = canny_edges(blurred)
    results["5. Sobel"] = sobel_edges(blurred)
    results["6. Laplacian"] = laplacian_edges(blurred)
    return results


def canny_batch(blurred_images):
    """Canny edge map for every image in a batch (N,H,W) -> (N,H,W)."""
    return np.stack([canny_edges(img) for img in blurred_images])


def edge_density(edge_map):
    """Fraction of pixels marked as edge (value > 0) in a binary edge map."""
    return float((edge_map > 0).mean())
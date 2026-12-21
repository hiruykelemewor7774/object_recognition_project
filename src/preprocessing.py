"""Image preprocessing: resize, grayscale, noise reduction, normalisation."""
import cv2
import numpy as np

from . import config


def resize_image(image, size=config.IMAGE_SIZE):
    """Enlarge an image to size x size with bicubic interpolation."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)


def to_grayscale(image_rgb):
    """RGB -> grayscale using Y = 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def reduce_noise(gray, kernel=config.BLUR_KERNEL, sigma=config.BLUR_SIGMA):
    """Gaussian blur - suppresses noise so edge detectors fire less on it."""
    return cv2.GaussianBlur(gray, (kernel, kernel), sigma)


def normalize_to_unit(images):
    """Scale uint8 pixels from [0, 255] to float32 [0, 1]."""
    return images.astype(np.float32) / 255.0


def preprocess_batch(images_rgb, size=config.IMAGE_SIZE):
    """Run resize -> grayscale -> blur on a whole batch.

    Returns a dict with three uint8 arrays:
      resized_rgb (N,size,size,3), gray (N,size,size), blurred (N,size,size)
    """
    resized = np.stack([resize_image(img, size) for img in images_rgb])
    gray = np.stack([to_grayscale(img) for img in resized])
    blurred = np.stack([reduce_noise(g) for g in gray])
    return {"resized_rgb": resized, "gray": gray, "blurred": blurred}


def prepare_cnn_inputs(images_rgb):
    """The CNN works on the original 32x32 RGB images scaled to [0, 1]."""
    return normalize_to_unit(images_rgb)
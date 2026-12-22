"""Fast unit tests (no dataset, no TensorFlow needed):   pytest -q

They use small synthetic images, so they run in a few seconds.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from src import config
from src.dataset_loader import _sample_indices, load_cifar10_subset
from src.edge_detection import apply_all_edge_detectors, canny_edges, edge_density, laplacian_edges, sobel_edges
from src.evaluation import compute_metrics
from src.feature_extraction import extract_hog, extract_hog_batch
from src.preprocessing import normalize_to_unit, preprocess_batch, reduce_noise, to_grayscale


@pytest.fixture
def random_images():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)


def test_preprocess_batch_shapes_and_types(random_images):
    out = preprocess_batch(random_images)
    assert out["resized_rgb"].shape == (4, 64, 64, 3)
    assert out["gray"].shape == (4, 64, 64) and out["blurred"].shape == (4, 64, 64)
    assert out["gray"].dtype == np.uint8


def test_grayscale_weights():
    red = np.zeros((2, 2, 3), dtype=np.uint8)
    red[..., 0] = 255
    assert int(to_grayscale(red)[0, 0]) == pytest.approx(0.299 * 255, abs=1)


def test_blur_keeps_constant_image_constant():
    flat = np.full((16, 16), 90, dtype=np.uint8)
    assert (reduce_noise(flat) == 90).all()


def test_normalize_range(random_images):
    scaled = normalize_to_unit(random_images)
    assert scaled.dtype == np.float32 and 0.0 <= scaled.min() and scaled.max() <= 1.0


def test_edge_detectors_find_a_vertical_step_edge():
    image = np.zeros((64, 64), dtype=np.uint8)
    image[:, 32:] = 255
    image = reduce_noise(image)
    sobel = sobel_edges(image)
    assert sobel[:, 28:36].max() > 200            # strong response at the step
    assert sobel[:, :20].max() == 0               # nothing far from the edge
    assert laplacian_edges(image)[:, 28:36].max() > 0
    canny = canny_edges(image)
    assert set(np.unique(canny)) <= {0, 255} and canny[:, 28:36].any()


def test_edge_detectors_return_nothing_on_flat_image():
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert sobel_edges(flat).max() == 0 and laplacian_edges(flat).max() == 0
    assert edge_density(canny_edges(flat)) == 0.0


def test_six_stage_comparison(random_images):
    stages = apply_all_edge_detectors(random_images[0])
    assert len(stages) == 6
    assert all(img.shape[:2] == (64, 64) for img in stages.values())


def test_hog_feature_length():
    image = np.random.default_rng(1).integers(0, 256, size=(64, 64), dtype=np.uint8)
    assert extract_hog(image).shape == (1764,)
    assert extract_hog_batch(np.stack([image, image])).shape == (2, 1764)


def test_compute_metrics_perfect_and_known_case():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert compute_metrics(y, y)["accuracy"] == 1.0
    pred = np.array([0, 1, 2, 0, 1, 1])          # one mistake out of six
    metrics = compute_metrics(y, pred)
    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert all(0 <= v <= 1 for v in metrics.values())


def test_sampling_is_reproducible_and_balanced():
    labels = np.repeat([0, 1, 2], 50)
    a = _sample_indices(labels, 10, np.random.default_rng(42))
    b = _sample_indices(labels, 10, np.random.default_rng(42))
    assert (a == b).all()
    assert [int((labels[a] == c).sum()) for c in range(3)] == [10, 10, 10]


def test_sampling_rejects_too_many_images():
    with pytest.raises(ValueError):
        _sample_indices(np.repeat([0, 1, 2], 5), 10, np.random.default_rng(0))


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        load_cifar10_subset(source="nowhere")


def test_class_names_are_the_three_assignment_classes():
    assert config.CLASS_NAMES == ["airplane", "automobile", "bird"]
from pathlib import Path

import numpy as np
import pytest

from make_qmnist_test import colorize, config_dir
from src.multicolor_mnist import MultiColorMNIST, group_counts

FOLDER = config_dir(Path("data"), 0.01, 0.05, 4)
pytestmark = pytest.mark.skipif(
    not (FOLDER / "qmnist_test" / "images.npy").exists(),
    reason="run `python make_qmnist_test.py` first",
)


def test_colorize_reproduces_debian_valid_split():
    from torchvision.datasets import MNIST

    images = np.load(FOLDER / "valid" / "images.npy")
    gray = MNIST("data/original_mnist", train=False, download=False).data.numpy()
    rebuilt = colorize(gray, images[:, 0, 0, :], images[:, 0, 27, :])
    assert np.array_equal(rebuilt, images)


def test_qmnist_test_shape_groups_and_independent_colors():
    dataset = MultiColorMNIST("data", "qmnist_test")
    assert len(dataset) == 50_000
    sample = dataset[0]
    assert sample["image"].shape == (3, 28, 28)
    counts = group_counts(dataset)
    # Independent uniform colors: about 1% AA, 9% AC, 9% CA, 81% CC.
    assert counts == {"AA": 503, "AC": 4463, "CA": 4481, "CC": 40553}
    attrs = np.asarray(dataset.attrs)
    for side in (1, 2):
        assert abs(np.mean(attrs[:, side] == attrs[:, 0]) - 0.1) < 0.01


def test_qmnist_test_images_are_built_from_qmnist_digits():
    from torchvision.datasets import QMNIST

    dataset = MultiColorMNIST("data", "qmnist_test")
    images = np.asarray(dataset.images[:256])
    gray = QMNIST("data/qmnist", what="test50k", download=False, compat=False).data[:256].numpy()
    rebuilt = colorize(gray, images[:, 0, 0, :], images[:, 0, 27, :])
    assert np.array_equal(rebuilt, images)

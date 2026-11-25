import torch
import numpy as np
from torchvision.datasets import MNIST

from interventions import OriginalPairs, augment, magnitude_prune
from src.model import SmallCNN
from src.multicolor_mnist import MultiColorMNIST


def test_intervention_changes_only_requested_half_and_preserves_digit():
    images = torch.zeros(2, 3, 28, 28)
    raw = torch.zeros(2, 1, 28, 28)
    raw[:, :, 10, 5] = 1
    raw[:, :, 10, 20] = 1
    colors = torch.full((2, 2, 3), 0.3)
    left = augment(images, raw, "left", colors)
    assert torch.equal(left[:, :, :, 14:], images[:, :, :, 14:])
    assert torch.all(left[:, :, 10, 5] == 1)
    assert torch.allclose(left[:, :, 0, 0], torch.full((2, 3), 0.3))
    both = augment(images, raw, "both", colors)
    assert torch.all(both[:, :, 10, 5] == 1)
    assert torch.all(both[:, :, 10, 20] == 1)


def test_global_pruning_achieves_requested_sparsity():
    model = SmallCNN()
    assert abs(magnitude_prune(model, 0.5) - 0.5) < 1e-4


def test_original_digits_reconstruct_colored_training_images():
    colored = MultiColorMNIST("data", "train")
    raw = MNIST("data/original_mnist", train=True, download=False)
    OriginalPairs(colored, raw)  # validates the full ordered label sequence
    images = torch.from_numpy(np.asarray(colored.images[:128]).copy()).permute(0, 3, 1, 2).float() / 255
    grayscale = raw.data[:128].unsqueeze(1).float() / 255
    colors = torch.stack((images[:, :, 0, 0], images[:, :, 0, -1]), dim=1)
    assert torch.allclose(augment(images, grayscale, "both", colors), images, atol=1e-6)

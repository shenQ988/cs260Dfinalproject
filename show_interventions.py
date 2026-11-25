"""Create examples showing exactly which background pixels are randomized."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.datasets import MNIST

from interventions import OriginalPairs, augment, make_color_bank, sample_colors
from src.multicolor_mnist import MultiColorMNIST


def main():
    ds = MultiColorMNIST("data", "train")
    raw = MNIST("data/original_mnist", train=True, download=False)
    pairs = OriginalPairs(ds, raw)
    indices = [int(np.flatnonzero(np.asarray(ds.attrs)[:, 0] == digit)[0]) for digit in (0, 1, 2, 3, 4)]
    examples = [pairs[i] for i in indices]
    original = torch.stack([x["image"] for x in examples])
    grayscale = torch.stack([x["raw"] for x in examples])
    colors = sample_colors(make_color_bank(ds), len(examples), np.random.default_rng(260), "cpu")
    versions = [original] + [augment(original, grayscale, condition, colors) for condition in ("left", "right", "both")]
    fig, axes = plt.subplots(len(examples), len(versions), figsize=(7, 8))
    for row in range(len(examples)):
        for col, version in enumerate(versions):
            axes[row, col].imshow(version[row].permute(1, 2, 0), interpolation="nearest")
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(("Original", "Left random", "Right random", "Both random")[col], fontsize=10)
    fig.suptitle("Same digit, different background colors", fontsize=14)
    fig.tight_layout()
    out = Path("outputs/interventions")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "background_examples.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

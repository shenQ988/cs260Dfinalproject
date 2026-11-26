from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


GROUP_NAMES = ("AA", "AC", "CA", "CC")


class MultiColorMNIST(Dataset):
    """PyTorch interface for the official DebiAN Multi-Color MNIST release.

    Each item is a dictionary so later team members can select examples by
    index and intervene on either shortcut without changing the shared API.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        left_skew: float = 0.01,
        right_skew: float = 0.05,
        severity: int = 4,
    ) -> None:
        # "qmnist_test" is not part of the DebiAN release; build it with
        # make_qmnist_test.py. It is the held-out test set for final numbers.
        if split not in {"train", "valid", "qmnist_test"}:
            raise ValueError(
                f"split must be 'train', 'valid' or 'qmnist_test', got {split!r}"
            )

        folder = (
            Path(root)
            / "multi_color_mnist"
            / f"ColoredMNIST-SkewedA{left_skew}-SkewedB{right_skew}-Severity{severity}"
            / split
        )
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset split not found at {folder}. See README.md for download steps."
            )

        self.images = np.load(folder / "images.npy", mmap_mode="r")
        self.attrs = np.load(folder / "attrs.npy", mmap_mode="r")

    def __len__(self) -> int:
        return int(self.attrs.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # copy() makes the memory-mapped NumPy view writable for PyTorch.
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float()
        image = image.div_(255.0)
        digit, left_color, right_color = map(int, self.attrs[index])
        left_aligned = digit == left_color
        right_aligned = digit == right_color
        group = 2 * int(not left_aligned) + int(not right_aligned)

        return {
            "image": image,
            "target": torch.tensor(digit, dtype=torch.long),
            "left_color": torch.tensor(left_color, dtype=torch.long),
            "right_color": torch.tensor(right_color, dtype=torch.long),
            "group": torch.tensor(group, dtype=torch.long),
            "index": torch.tensor(index, dtype=torch.long),
        }


def group_counts(dataset: MultiColorMNIST) -> dict[str, int]:
    attrs = np.asarray(dataset.attrs)
    left_aligned = attrs[:, 0] == attrs[:, 1]
    right_aligned = attrs[:, 0] == attrs[:, 2]
    groups = 2 * (~left_aligned).astype(np.int64) + (~right_aligned).astype(np.int64)
    return {name: int((groups == group).sum()) for group, name in enumerate(GROUP_NAMES)}


"""Build a held-out Multi-Color MNIST test set from QMNIST's 50k extra digits.

The DebiAN `valid` split was used to choose the hard-pruning ratio and the JTT
weight, so it is a validation set, not a test set. Its digits are the official
MNIST test digits, so recoloring them would not be fresh either.

QMNIST (Yadav & Bottou, 2019) reconstructed the full 60k MNIST test pool. Its
`test50k` subset holds 50,000 digits that are not in MNIST, from the same
source and preprocessing. This script colors them exactly like the DebiAN
evaluation split:

* left and right color labels are drawn independently and uniformly over 0-9,
  so both colors are independent of the digit;
* each label's RGB value is drawn from the colors actually used for that label
  in the DebiAN `valid` split (a fixed palette plus small per-image noise);
* pixels are min(gray_digit + color, 255) on each 14-column half, in integers,
  which reproduces every DebiAN `valid` image exactly from MNIST.

Output: data/multi_color_mnist/<config>/qmnist_test/{images,attrs}.npy plus
metadata.json. Load it with MultiColorMNIST(root, "qmnist_test").
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST, QMNIST

from src.multicolor_mnist import GROUP_NAMES


def config_dir(root: Path, left_skew: float, right_skew: float, severity: int) -> Path:
    return (
        root
        / "multi_color_mnist"
        / f"ColoredMNIST-SkewedA{left_skew}-SkewedB{right_skew}-Severity{severity}"
    )


def colorize(gray: np.ndarray, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
    """DebiAN construction: add a constant RGB per half and clip at 255.

    gray: (N, 28, 28) uint8; left_rgb, right_rgb: (N, 3) uint8.
    Returns (N, 28, 28, 3) uint8.
    """
    gray = gray.astype(np.int32)[..., None]
    images = np.empty(gray.shape[:3] + (3,), dtype=np.int32)
    images[:, :, :14] = gray[:, :, :14] + left_rgb.astype(np.int32)[:, None, None, :]
    images[:, :, 14:] = gray[:, :, 14:] + right_rgb.astype(np.int32)[:, None, None, :]
    return np.minimum(images, 255).astype(np.uint8)


def palette_from_split(images: np.ndarray, attrs: np.ndarray) -> list[list[np.ndarray]]:
    """palette[side][label] = (k, 3) uint8 array of RGB values seen in the split.

    MNIST corner pixels are always 0, so the corner equals the background color.
    """
    corners = (np.asarray(images[:, 0, 0, :]), np.asarray(images[:, 0, 27, :]))
    return [
        [corners[side][attrs[:, side + 1] == label] for label in range(10)]
        for side in range(2)
    ]


def image_hashes(array: np.ndarray) -> set[bytes]:
    return {hashlib.sha1(image.tobytes()).digest() for image in array}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--left-skew", type=float, default=0.01)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--severity", type=int, default=4)
    parser.add_argument("--seed", type=int, default=260)
    args = parser.parse_args()

    folder = config_dir(args.data_root, args.left_skew, args.right_skew, args.severity)
    valid_images = np.load(folder / "valid" / "images.npy")
    valid_attrs = np.load(folder / "valid" / "attrs.npy")

    # Sanity check: the integer construction must reproduce DebiAN `valid`.
    mnist_test = MNIST(args.data_root / "original_mnist", train=False, download=True)
    rebuilt = colorize(
        mnist_test.data.numpy(), valid_images[:, 0, 0, :], valid_images[:, 0, 27, :]
    )
    if not np.array_equal(rebuilt, valid_images):
        raise RuntimeError("colorize() does not reproduce the DebiAN valid split")

    qmnist = QMNIST(args.data_root / "qmnist", what="test50k", download=True, compat=False)
    gray = qmnist.data.numpy()
    digits = qmnist.targets[:, 0].numpy().astype(np.int64)
    if int(qmnist.targets[:, 6].sum()) != 0:
        raise RuntimeError("QMNIST test50k unexpectedly contains flagged duplicates")
    if int(gray[:, 0, 0].max()) != 0 or int(gray[:, 0, 27].max()) != 0:
        raise RuntimeError("QMNIST corners contain digit pixels")

    # No digit image may be pixel-identical to one in MNIST train or test.
    mnist_train = MNIST(args.data_root / "original_mnist", train=True, download=True)
    seen = image_hashes(mnist_train.data.numpy()) | image_hashes(mnist_test.data.numpy())
    overlap = sum(hashlib.sha1(image.tobytes()).digest() in seen for image in gray)
    if overlap:
        raise RuntimeError(f"{overlap} QMNIST test50k digits are identical to MNIST digits")

    rng = np.random.default_rng(args.seed)
    palette = palette_from_split(valid_images, valid_attrs)
    labels = rng.integers(0, 10, size=(len(gray), 2))
    rgb = np.empty((len(gray), 2, 3), dtype=np.uint8)
    for side in range(2):
        for label in range(10):
            rows = np.flatnonzero(labels[:, side] == label)
            choices = palette[side][label]
            rgb[rows, side] = choices[rng.integers(0, len(choices), size=len(rows))]

    images = colorize(gray, rgb[:, 0], rgb[:, 1])
    attrs = np.column_stack([digits, labels[:, 0], labels[:, 1]]).astype(np.int64)

    groups = 2 * (attrs[:, 0] != attrs[:, 1]) + (attrs[:, 0] != attrs[:, 2])
    group_counts = {name: int((groups == g).sum()) for g, name in enumerate(GROUP_NAMES)}

    out = folder / "qmnist_test"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "images.npy", images)
    np.save(out / "attrs.npy", attrs)
    metadata = {
        "source": "QMNIST test50k (digits not in MNIST)",
        "color_palette": "per-label RGB values from the DebiAN valid split",
        "color_assignment": "left and right labels independent and uniform over 0-9",
        "seed": args.seed,
        "size": int(len(attrs)),
        "group_counts": group_counts,
        "digit_counts": np.bincount(digits, minlength=10).tolist(),
        "sha1_images": hashlib.sha1(images.tobytes()).hexdigest(),
        "sha1_attrs": hashlib.sha1(attrs.tobytes()).hexdigest(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

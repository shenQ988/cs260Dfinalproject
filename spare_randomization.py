"""SPARE + background randomization (both sides) on Multi-Color MNIST.

Stage 1 is plain SPARE: train on the ORIGINAL images, then cluster each digit's
outputs. Stage 2 keeps the same model and optimizer, draws images with SPARE's
sampling probabilities, and repaints both backgrounds on every draw.

No setting is tuned here: everything matches spare.py and interventions.py.

    python spare_randomization.py
"""
# ----------------------------------------------------------------------------
# What we borrow from each file
# ----------------------------------------------------------------------------
# Nothing here is a new method. We combine pieces we already have.
#
#   spare.py             train_epoch             one ordinary training pass (Stage 1)
#                        model_logits            the model's outputs for every training image
#                        cluster_by_class        k-means per digit, silhouette picks how many
#                        sampling_probabilities  small clusters get drawn more often
#   interventions.py     OriginalPairs           each colored image + its uncolored digit
#                        make_color_bank         background colors seen in training
#                        sample_colors           random new left and right colors
#                        augment                 paints those colors behind the digit
#   jtt.py               make_loader, write_csv, METRICS   small helpers (no JTT method)
#   train_erm.py         choose_device, set_seed, evaluate
#   src/model.py         SmallCNN                the same network as every other run
#   src/multicolor_mnist.py  MultiColorMNIST     loads train, valid and qmnist_test
#
# Importing from a file does not run that file's experiment or change its outputs.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import MNIST

from interventions import OriginalPairs, augment, make_color_bank, sample_colors
from jtt import METRICS, make_loader, write_csv
from spare import cluster_by_class, model_logits, sampling_probabilities, train_epoch
from src.model import SmallCNN
from src.multicolor_mnist import MultiColorMNIST
from train_erm import choose_device, evaluate, set_seed


# ----------------------------------------------------------------------------
# Section 1: Settings
# ----------------------------------------------------------------------------
# The same defaults as spare.py: 5 epochs (1 for Stage 1, 4 for Stage 2), batch
# size 512, Adam at 1e-3, seeds 0 1 2. Results go to their own folder,
# outputs/spare_randomization, so nothing from earlier runs is overwritten.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPARE + background randomization")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/spare_randomization"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--separation-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--max-clusters", type=int, default=6)
    p.add_argument("--silhouette-threshold", type=float, default=0.9)
    p.add_argument("--low-silhouette-power", type=float, default=2.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------------------
# Section 2: One full run for one seed
# ----------------------------------------------------------------------------
# Stage 1, then clustering, then Stage 2, then saving and scoring the model.
def run_seed(args, train, pairs, bank, eval_loaders, seed, device) -> list[dict]:
    # Stage 1: identical to spare.py. No randomization, because the clusters
    # depend on the model picking up the color shortcuts.
    set_seed(seed)
    # Shuffled batches of the colored training images, as in spare.py.
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers,
                        generator=torch.Generator().manual_seed(seed))
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for _ in range(args.separation_epochs):
        train_epoch(model, loader, optimizer, criterion, device)

    # Cluster the original images and turn clusters into sampling probabilities.
    # targets = the digit of each image. logits = the model's 10 outputs per image.
    # Group labels (AA, AC, CA, CC) are never used.
    targets = np.asarray(train.attrs)[:, 0]
    logits = model_logits(model, train, args, seed, device)
    cluster_ids, class_info = cluster_by_class(logits, targets, args, seed)
    probabilities = sampling_probabilities(cluster_ids, targets, class_info)

    # Stage 2: SPARE resampling plus randomization of both backgrounds.
    # The sampler picks WHICH images we see (from SPARE). augment() below changes
    # WHAT they look like (from interventions.py). The model is not reset.
    sampler = WeightedRandomSampler(
        torch.from_numpy(probabilities), num_samples=len(train), replacement=True,
        generator=torch.Generator().manual_seed(seed + 10_000))
    resampled = DataLoader(pairs, batch_size=args.batch_size, sampler=sampler,
                           num_workers=args.num_workers)
    color_rng = np.random.default_rng(seed + 80_000)  # same as interventions.py
    for epoch in range(args.separation_epochs + 1, args.epochs + 1):
        model.train()
        for batch in resampled:
            # colored image, and the same digit without any color
            images = batch["image"].to(device)
            raw = batch["raw"].to(device)
            # new colors, chosen without looking at the digit, then repaint
            colors = sample_colors(bank, len(images), color_rng, device)
            images = augment(images, raw, "both", colors)
            # ordinary cross-entropy: no 50x weight, SPARE only changes sampling
            loss = criterion(model(images), batch["target"].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"seed={seed} stage2 epoch={epoch}/{args.epochs}", flush=True)

    # Save the trained model so it can be re-scored later without retraining.
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "seed": seed},
               checkpoint_dir / f"spare_randomization_seed_{seed}.pt")

    # One trained model, scored on both splits.
    rows = []
    for split, eval_loader in eval_loaders.items():
        metrics = evaluate(model, eval_loader, device)
        rows.append({"seed": seed, "split": split, **metrics})
        print(f"seed={seed} {split} worst={metrics['worst_group_accuracy']:.4f}", flush=True)
    return rows


# ----------------------------------------------------------------------------
# Section 3: The full experiment
# ----------------------------------------------------------------------------
#   a. Load the training images, their uncolored originals and the color bank.
#   b. Load both evaluation splits. Randomization is never applied to them.
#   c. Run once per seed, saving the per-seed table after each one.
#   d. Print mean and sample standard deviation for each split.
def main() -> None:
    args = parse_args()
    if not 1 <= args.separation_epochs < args.epochs:
        raise ValueError("--separation-epochs must be at least 1 and less than --epochs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    print(f"device={device}")

    train = MultiColorMNIST(args.data_root, "train")
    original = MNIST(args.data_root / "original_mnist", train=True, download=False)
    pairs = OriginalPairs(train, original)
    bank = make_color_bank(train)
    eval_loaders = {
        split: make_loader(MultiColorMNIST(args.data_root, split),
                           args.batch_size, False, args.num_workers, 0)
        for split in ("valid", "qmnist_test")
    }

    rows = []
    for seed in args.seeds:
        rows += run_seed(args, train, pairs, bank, eval_loaders, seed, device)
        write_csv(args.output_dir / "per_seed_results.csv", rows)

    # Sample standard deviation (ddof=1), to match Table 1.
    print("\nmean ± sample std (%)")
    for split in eval_loaders:
        for metric in METRICS:
            values = 100 * np.array([r[metric] for r in rows if r["split"] == split])
            std = values.std(ddof=1) if len(values) > 1 else float("nan")
            print(f"{split:>12} {metric:<26} {values.mean():6.2f} ± {std:.2f}")


if __name__ == "__main__":
    main()

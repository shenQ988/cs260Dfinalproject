"""Background randomization and pruning experiments on Multi-Color MNIST.

Uses the original MNIST pixels and empirical colors from the released training
images. The release's `valid` split has already been used for exploratory
selection in this project; the results here must not be called a fresh test.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST

from jtt import METRICS, aggregate, weighted_cross_entropy
from src.model import SmallCNN
from src.multicolor_mnist import MultiColorMNIST
from train_erm import choose_device, evaluate, set_seed


class OriginalPairs(Dataset):
    """Pairs released examples with the corresponding uncolored MNIST pixels."""

    def __init__(self, colored: MultiColorMNIST, original: MNIST):
        if len(colored) != len(original) or not np.array_equal(
            np.asarray(colored.attrs)[:, 0], original.targets.numpy()
        ):
            raise ValueError("MNIST and colored labels do not match in order")
        self.colored = colored
        self.original = original

    def __len__(self):
        return len(self.colored)

    def __getitem__(self, index):
        item = self.colored[index]
        item["raw"] = self.original.data[index].unsqueeze(0).float().div(255)
        return item


def make_color_bank(dataset: MultiColorMNIST):
    """Extract corner pixels: original MNIST training corners are black."""
    attrs = np.asarray(dataset.attrs)
    return [
        [torch.from_numpy(np.asarray(dataset.images[attrs[:, side + 1] == label, 0, col, :]).copy()).float().div(255)
         for label in range(10)]
        for side, col in ((0, 0), (1, 27))
    ]


def augment(images, raw, side, colors):
    """Replace one or both backgrounds while preserving the MNIST pixels.

    The dataset generator adds a constant RGB background to the original gray
    digit and clips to one. Untouched halves are copied byte-for-byte.
    """
    if side not in ("left", "right", "both"):
        raise ValueError(side)
    result = images.clone()
    for index, (start, end) in enumerate(((0, 14), (14, 28))):
        if side in (("left", "both") if index == 0 else ("right", "both")):
            color = colors[:, index, :, None, None]
            result[:, :, :, start:end] = (raw[:, :, :, start:end] + color).clamp(0, 1)
    return result


def sample_colors(bank, size, rng, device):
    result = torch.empty(size, 2, 3)
    for side in range(2):
        labels = rng.integers(0, 10, size=size)
        for label in range(10):
            positions = np.flatnonzero(labels == label)
            if len(positions):
                values = bank[side][label]
                indices = rng.integers(0, len(values), size=len(positions))
                result[positions, side] = values[indices]
    return result.to(device)


def train_condition(name, seed, pairs, valid_loader, bank, args, device):
    set_seed(seed + 10000)
    rng = np.random.default_rng(seed + 80000)
    generator = torch.Generator().manual_seed(seed + 10000)
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, generator=generator)
    errors = torch.from_numpy(np.load(args.jtt_dir / f"errors_seed_{seed}.npy"))
    side = "both" if name == "combined" else name
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            images = batch["image"].to(device)
            raw = batch["raw"].to(device)
            images = augment(images, raw, side, sample_colors(bank, len(images), rng, device))
            targets = batch["target"].to(device)
            logits = model(images)
            if name == "combined":
                error = errors[batch["index"]].to(device)
                loss = weighted_cross_entropy(logits, targets, error, 50.0)
            else:
                loss = nn.functional.cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"{name} seed={seed} epoch={epoch + 1}/{args.epochs}", flush=True)
    metrics = evaluate(model, valid_loader, device)
    args.output_dir.joinpath("checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "condition": name, "seed": seed},
               args.output_dir / "checkpoints" / f"{name}_seed_{seed}.pt")
    print(f"RESULT {name} seed={seed} overall={metrics['overall_accuracy']:.4f} worst={metrics['worst_group_accuracy']:.4f}", flush=True)
    return {"condition": name, "seed": seed, **metrics}


def load_model(path, device):
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model_state"])
    return model


def magnitude_prune(model, amount):
    layers = [(module, "weight") for module in model.modules() if isinstance(module, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=amount)
    for module, parameter in layers:
        prune.remove(module, parameter)
    zeros = sum(int((layer.weight == 0).sum()) for layer, _ in layers)
    total = sum(layer.weight.numel() for layer, _ in layers)
    return zeros / total


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/interventions"))
    p.add_argument("--jtt-dir", type=Path, default=Path("outputs/jtt"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--conditions", nargs="+", default=["left", "right", "both", "combined"])
    p.add_argument("--skip-training", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    print(f"device={device}", flush=True)
    colored = MultiColorMNIST("data", "train")
    valid = MultiColorMNIST("data", "valid")
    raw = MNIST("data/original_mnist", train=True, download=False)
    if int((raw.data[:, 0, 0] != 0).sum()) or int((raw.data[:, 0, 27] != 0).sum()):
        raise ValueError("MNIST corners contain digit pixels; empirical color bank invalid")
    pairs = OriginalPairs(colored, raw)
    bank = make_color_bank(colored)
    valid_loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False)
    dense_rows = []
    for condition in args.conditions:
        for seed in args.seeds:
            if args.skip_training:
                model = load_model(args.output_dir / "checkpoints" / f"{condition}_seed_{seed}.pt", device)
                row = {"condition": condition, "seed": seed, **evaluate(model, valid_loader, device)}
            else:
                row = train_condition(condition, seed, pairs, valid_loader, bank, args, device)
            dense_rows.append(row)
            write_rows(args.output_dir / "dense_results.csv", dense_rows)

    prune_rows = []
    parents = ("erm", "jtt", "both", "combined")
    for parent in parents:
        for seed in args.seeds:
            if parent == "erm":
                path = Path(f"outputs/erm/checkpoints/erm_seed_{seed}.pt")
            elif parent == "jtt":
                path = args.jtt_dir / "checkpoints" / f"jtt_factor_50_seed_{seed}.pt"
            else:
                path = args.output_dir / "checkpoints" / f"{parent}_seed_{seed}.pt"
            for amount in (0.3, 0.5, 0.7):
                model = load_model(path, device)
                actual = magnitude_prune(model, amount)
                metrics = evaluate(model, valid_loader, device)
                prune_rows.append({"parent": parent, "seed": seed, "sparsity": amount, "actual_sparsity": actual, **metrics})
                print(f"PRUNE {parent} seed={seed} sparsity={amount:.1f} worst={metrics['worst_group_accuracy']:.4f}", flush=True)
                write_rows(args.output_dir / "pruning_results.csv", prune_rows)

    summaries = {name: aggregate([r for r in dense_rows if r["condition"] == name]) for name in args.conditions}
    pruning = {f"{parent}_{amount:g}": aggregate([r for r in prune_rows if r["parent"] == parent and r["sparsity"] == amount])
               for parent in parents for amount in (0.3, 0.5, 0.7)}
    with (args.output_dir / "summary.json").open("w") as f:
        json.dump({"dense": summaries, "pruning": pruning,
                   "note": "Exploratory release validation set was previously used to choose JTT weight 50. All pruning is one-shot, no fine tuning."}, f, indent=2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, color in zip(parents, ("#4C78A8", "#59A14F", "#F28E2B", "#B279A2")):
        dense_path = Path("outputs/erm/summary.json") if name == "erm" else args.jtt_dir / "summary.json"
        if name == "erm":
            dense = json.loads(dense_path.read_text())
        elif name == "jtt":
            dense = json.loads(dense_path.read_text())["jtt"]
        else:
            dense = summaries[name]
        values = [dense["worst_group_accuracy"]["mean"]] + [pruning[f"{name}_{a:g}"]["worst_group_accuracy"]["mean"] for a in (0.3, 0.5, 0.7)]
        axes[1].plot([0, 30, 50, 70], np.array(values) * 100, marker="o", label=name.upper(), color=color)
    names = ["left", "right", "both", "combined"]
    for name, color in zip(names, ("#4C78A8", "#E15759", "#F28E2B", "#B279A2")):
        vals = [summaries[name][f"group_{g}_accuracy"]["mean"] * 100 for g in ("AA", "AC", "CA", "CC")]
        axes[0].plot(["AA", "AC", "CA", "CC"], vals, marker="o", label=name.title(), color=color)
    axes[0].set(title="Background interventions", ylabel="Group accuracy (%)", ylim=(0, 105))
    axes[1].set(title="One-shot weight pruning", xlabel="Weights set to zero (%)", ylabel="Worst-group accuracy (%)", ylim=(0, 105))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Multiple shortcuts: intervention and pruning (three-seed mean)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "intervention_pruning.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

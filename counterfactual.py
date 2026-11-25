"""Measure prediction changes after changing left or right background alone."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST

from interventions import OriginalPairs, augment, load_model, make_color_bank, sample_colors
from src.multicolor_mnist import MultiColorMNIST
from train_erm import choose_device


@torch.inference_mode()
def compare(model, loader, bank, device):
    model.eval()
    rng = np.random.default_rng(20261125)
    counts = {name: {"flips": 0, "correct": 0} for name in ("original", "left", "right", "both")}
    total = 0
    for batch in loader:
        images = batch["image"].to(device)
        raw = batch["raw"].to(device)
        target = batch["target"].to(device)
        colors = sample_colors(bank, len(images), rng, device)
        predicted = model(images).argmax(1)
        for name in counts:
            changed = images if name == "original" else augment(images, raw, name, colors)
            pred = predicted if name == "original" else model(changed).argmax(1)
            counts[name]["flips"] += int((pred != predicted).sum())
            counts[name]["correct"] += int((pred == target).sum())
        total += len(images)
    return {f"{name}_{key}": value / total for name, stats in counts.items() for key, value in stats.items()}


def main():
    device = choose_device()
    train = MultiColorMNIST("data", "train")
    valid = MultiColorMNIST("data", "valid")
    original = MNIST("data/original_mnist", train=False, download=False)
    pairs = OriginalPairs(valid, original)
    loader = DataLoader(pairs, batch_size=512)
    bank = make_color_bank(train)
    out = Path("outputs/interventions")
    rows = []
    for name in ("erm", "jtt", "both", "combined"):
        for seed in (0, 1, 2):
            if name == "erm":
                path = Path(f"outputs/erm/checkpoints/erm_seed_{seed}.pt")
            elif name == "jtt":
                path = Path(f"outputs/jtt/checkpoints/jtt_factor_50_seed_{seed}.pt")
            else:
                path = out / "checkpoints" / f"{name}_seed_{seed}.pt"
            row = {"condition": name, "seed": seed, **compare(load_model(path, device), loader, bank, device)}
            rows.append(row)
            with (out / "counterfactual_results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"{name} seed={seed}: left flips={row['left_flips']:.3f}, right flips={row['right_flips']:.3f}", flush=True)
    summary = {name: {key: {"mean": float(np.mean([r[key] for r in rows if r["condition"] == name])),
                            "std": float(np.std([r[key] for r in rows if r["condition"] == name]))}
                      for key in rows[0] if key not in ("condition", "seed")}
               for name in ("erm", "jtt", "both", "combined")}
    (out / "counterfactual_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

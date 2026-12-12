"""SPARE after 50% (and other) weight prunings on the validation split (as in Table 3).

Nothing is trained. We load the saved SPARE models, zero the smallest 30%, 50%
or 70% of the weights (by magnitude), and score them again.

    python spare_pruning.py
"""
# ----------------------------------------------------------------------------
# What we borrow from each file
# ----------------------------------------------------------------------------
#   interventions.py     load_model       reads a saved model
#                        magnitude_prune  the same pruning used for ERM and JTT
#   jtt.py               write_csv, METRICS   saves the table, lists the scores
#   train_erm.py         choose_device, evaluate
#   src/multicolor_mnist.py  MultiColorMNIST
from __future__ import annotations

from pathlib import Path

import numpy as np
import json
import argparse
from torch.utils.data import DataLoader

from interventions import load_model, magnitude_prune
from jtt import METRICS, write_csv
from src.multicolor_mnist import MultiColorMNIST
from train_erm import choose_device, evaluate


# ----------------------------------------------------------------------------
# Score each SPARE model before and after pruning
# ----------------------------------------------------------------------------
# Pruning is global (all convolution and linear weights ranked together), done
# once, with no fine-tuning afterwards. These are the same choices as in
# interventions.py. We use the checkpoints from the validation run,
# outputs/spare, so "before" matches the SPARE validation numbers.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="outputs/spare/checkpoints")
    parser.add_argument("--prefix", default="spare")
    parser.add_argument("--output-dir", default="outputs/spare_pruning")
    args = parser.parse_args()

    device = choose_device()
    loader = DataLoader(MultiColorMNIST("data", "valid"), batch_size=512)
    # output_dir = Path("outputs/spare_pruning")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in (0, 1, 2):
        # path = Path(f"outputs/spare/checkpoints/spare_seed_{seed}.pt")
        path = Path(args.checkpoint_dir) / f"{args.prefix}_seed_{seed}.pt"
        for amount in (0.0, 0.3, 0.5, 0.7):
            model = load_model(path, device)  # reload so each starts unpruned
            actual = magnitude_prune(model, amount) if amount else 0.0
            rows.append({"seed": seed, "sparsity": amount, "actual_sparsity": actual,
                         **evaluate(model, loader, device)})
    write_csv(output_dir / "per_seed_results.csv", rows)

    # Summary JSON: mean and sample std (ddof=1) for each pruning level.
    summary = {}
    for amount in (0.0, 0.3, 0.5, 0.7):
        chosen = [r for r in rows if r["sparsity"] == amount]
        summary[f"{amount:.0%}"] = {}
        for metric in METRICS:
            values = np.array([r[metric] for r in chosen])
            summary[f"{amount:.0%}"][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
    text = json.dumps(summary, indent=2)
    print(text)
    (output_dir / "summary.json").write_text(text)


if __name__ == "__main__":
    main()

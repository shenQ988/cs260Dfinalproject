"""Held-out analyses on the QMNIST test set: repaint test and confidence intervals.

Two checks that make the main findings held-out and quantify their uncertainty:

1. Repaint test (as in counterfactual.py, which used the validation split): repaint only the left or
   only the right background of each QMNIST test image with a random color, and count how often the
   prediction changes. This shows which shortcut each model relies on.
2. Bootstrap confidence intervals: resample test images within each group (2,000 times) and recompute
   the seed-averaged worst-group accuracy, giving a 95% interval for each method and for the
   JTT - ERM difference.

Uses the checkpoints evaluated by evaluate_qmnist_test.py (run it first). Evaluation only: no model
is trained or tuned here.

    python heldout_analysis.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import QMNIST

from counterfactual import compare
from evaluate_qmnist_test import LABELS, checkpoint_path, retrained_path
from interventions import load_model, make_color_bank
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST

METHODS = ["erm", "hard", "random", "jtt", "left", "right", "both", "combined"]


class QMNISTTestPairs(Dataset):
    """QMNIST test images paired with their uncolored digits (same order as make_qmnist_test.py)."""

    def __init__(self, colored: MultiColorMNIST, raw_digits: torch.Tensor):
        if len(colored) != len(raw_digits):
            raise ValueError("colored and raw QMNIST test sets differ in size")
        self.colored = colored
        self.raw = raw_digits

    def __len__(self):
        return len(self.colored)

    def __getitem__(self, index):
        item = self.colored[index]
        item["raw"] = self.raw[index].unsqueeze(0).float().div(255)
        return item


def find_checkpoint(method: str, seed: int) -> Path:
    for path in (checkpoint_path(method, seed),
                 retrained_path(Path("outputs/qmnist_test/retrained"), method, seed)):
        if path.exists():
            return path
    raise FileNotFoundError(f"no checkpoint for {method} seed {seed}; run evaluate_qmnist_test.py first")


@torch.inference_mode()
def predictions(model, loader, device) -> np.ndarray:
    model.eval()
    return np.concatenate([model(b["image"].to(device)).argmax(1).cpu().numpy() for b in loader])


def worst_group(correct: np.ndarray, groups: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Worst-group accuracy; `correct` is (seeds, images), averaged over seeds after taking each minimum."""
    if idx is not None:
        correct, groups = correct[:, idx], groups[idx]
    per_group = np.stack([correct[:, groups == g].mean(1) for g in range(4)], axis=1)
    return float(per_group.min(1).mean())


def stratified_indices(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(np.flatnonzero(groups == g), size=(groups == g).sum(), replace=True)
                           for g in range(4)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/heldout_analysis"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    test = MultiColorMNIST(args.data_root, "qmnist_test")
    raw = QMNIST(args.data_root / "qmnist", what="test50k", download=False, compat=False).data
    pairs = QMNISTTestPairs(test, raw)
    # Sanity check: the pairing must rebuild the colored images exactly.
    from interventions import augment
    batch = next(iter(DataLoader(pairs, batch_size=64)))
    colors = torch.stack((batch["image"][:, :, 0, 0], batch["image"][:, :, 0, -1]), dim=1)
    assert torch.allclose(augment(batch["image"], batch["raw"], "both", colors), batch["image"], atol=1e-6)

    loader = DataLoader(pairs, batch_size=1000)
    plain_loader = DataLoader(test, batch_size=1000)
    bank = make_color_bank(MultiColorMNIST(args.data_root, "train"))
    attrs = np.asarray(test.attrs)
    groups = 2 * (attrs[:, 0] != attrs[:, 1]) + (attrs[:, 0] != attrs[:, 2])
    targets = attrs[:, 0]

    repaint_rows, correct = [], {}
    for method in METHODS:
        per_seed = []
        for seed in args.seeds:
            model = load_model(find_checkpoint(method, seed), device)
            per_seed.append(predictions(model, plain_loader, device) == targets)
            stats = compare(model, loader, bank, device)
            repaint_rows.append({"method": method, "seed": seed, **stats})
            print(f"{method} seed={seed}: left flips={stats['left_flips']:.3f} "
                  f"right flips={stats['right_flips']:.3f}", flush=True)
        correct[method] = np.stack(per_seed)

    with (args.output_dir / "repaint_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=repaint_rows[0].keys())
        writer.writeheader()
        writer.writerows(repaint_rows)

    rng = np.random.default_rng(0)
    boot = {m: [] for m in METHODS}
    diff = []
    for _ in range(args.bootstrap):
        idx = stratified_indices(groups, rng)
        values = {m: worst_group(correct[m], groups, idx) for m in METHODS}
        for m in METHODS:
            boot[m].append(values[m])
        diff.append(values["jtt"] - values["erm"])

    summary = {"repaint": {}, "worst_group_ci": {}, "note": (
        "Held-out QMNIST test set (50,000 images). Repaint: share of predictions that change when only one "
        "side is repainted with a random color. CI: 95% percentile bootstrap over test images (stratified by "
        f"group, {args.bootstrap} resamples) of the seed-averaged worst-group accuracy; it reflects test-set "
        "sampling only, while seed_std reflects training randomness.")}
    for m in METHODS:
        rows = [r for r in repaint_rows if r["method"] == m]
        summary["repaint"][m] = {k: float(np.mean([r[k] for r in rows]))
                                 for k in ("left_flips", "right_flips", "both_flips")}
        seed_values = [worst_group(correct[m][s:s + 1], groups) for s in range(len(args.seeds))]
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        summary["worst_group_ci"][m] = {"mean": worst_group(correct[m], groups),
                                        "ci_low": float(lo), "ci_high": float(hi),
                                        "seed_std": float(np.std(seed_values, ddof=1))}
    lo, hi = np.percentile(diff, [2.5, 97.5])
    summary["jtt_minus_erm"] = {"mean": float(np.mean(diff)), "ci_low": float(lo), "ci_high": float(hi)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'Method':<24}{'left flips':>11}{'right flips':>12}{'worst group':>13}{'95% CI':>18}")
    for m in METHODS:
        r, c = summary["repaint"][m], summary["worst_group_ci"][m]
        print(f"{LABELS[m]:<24}{r['left_flips'] * 100:>10.1f}%{r['right_flips'] * 100:>11.1f}%"
              f"{c['mean'] * 100:>12.1f}%   [{c['ci_low'] * 100:.1f}, {c['ci_high'] * 100:.1f}]")
    d = summary["jtt_minus_erm"]
    print(f"\nJTT - ERM worst-group: {d['mean'] * 100:+.1f} points, 95% CI [{d['ci_low'] * 100:+.1f}, {d['ci_high'] * 100:+.1f}]")


if __name__ == "__main__":
    main()

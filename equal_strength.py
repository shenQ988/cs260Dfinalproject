"""Equal-strength shortcuts: does JTT still shift the model from one color to the other?

In the main experiment the left color is the stronger shortcut (99% vs 95%), and JTT moved the model
from the left color toward the right one. This script reruns ERM and JTT on the DebiAN release where
both colors are 95% predictive (ColoredMNIST-SkewedA0.05-SkewedB0.05-Severity4), with the same model,
optimizer, epochs, seeds and JTT weight (50) as before. No setting is tuned here.

Each model is evaluated on that release's validation split and on the held-out QMNIST test set,
including the repaint test (share of predictions that change when only one side is repainted).

    python equal_strength.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import QMNIST

from counterfactual import compare
from heldout_analysis import QMNISTTestPairs
from interventions import load_model, make_color_bank
from jtt import identify_errors, train_identification_model, train_jtt_model
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST
from train_erm import evaluate, set_seed, train_one_seed

METRICS = ["overall_accuracy", "balanced_group_accuracy", "worst_group_accuracy",
           *[f"group_{g}_accuracy" for g in GROUP_NAMES]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/equal_strength"))
    parser.add_argument("--left-skew", type=float, default=0.05)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--upweight", type=float, default=50.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    train = MultiColorMNIST(args.data_root, "train", args.left_skew, args.right_skew, 4)
    valid = MultiColorMNIST(args.data_root, "valid", args.left_skew, args.right_skew, 4)
    test = MultiColorMNIST(args.data_root, "qmnist_test")  # same held-out set as the main experiment
    raw = QMNIST(args.data_root / "qmnist", what="test50k", download=False, compat=False).data
    pairs_loader = DataLoader(QMNISTTestPairs(test, raw), batch_size=1000)
    loaders = {"valid": DataLoader(valid, batch_size=1000), "qmnist_test": DataLoader(test, batch_size=1000)}
    bank = make_color_bank(train)

    attrs = np.asarray(train.attrs)
    groups = 2 * (attrs[:, 0] != attrs[:, 1]) + (attrs[:, 0] != attrs[:, 2])
    print("train groups:", {g: int((groups == i).sum()) for i, g in enumerate(GROUP_NAMES)}, flush=True)

    common = dict(batch_size=512, num_workers=0, learning_rate=1e-3, epochs=args.epochs,
                  identification_epochs=1, max_train_samples=None, output_dir=args.output_dir)
    rows, diagnostics = [], {}
    for seed in args.seeds:
        # ERM
        erm_args = argparse.Namespace(**common)
        train_one_seed(erm_args, seed, train, valid, device)
        (args.output_dir / f"history_seed_{seed}.json").unlink(missing_ok=True)
        models = {"erm": load_model(args.output_dir / "checkpoints" / f"erm_seed_{seed}.pt", device)}

        # JTT: identification model, error set, then the upweighted final model
        jtt_args = argparse.Namespace(**common)
        id_model = train_identification_model(jtt_args, train, seed, device)
        errors = identify_errors(id_model, train, jtt_args, seed, device)
        np.save(args.output_dir / f"errors_seed_{seed}.npy", errors)
        diagnostics[seed] = {g: int(((groups == i) & errors).sum()) for i, g in enumerate(GROUP_NAMES)}
        print(f"seed={seed} JTT error set: {int(errors.sum())} images, by group {diagnostics[seed]}", flush=True)
        train_jtt_model(jtt_args, train, valid, errors, args.upweight, seed, device, save_checkpoint=True)
        models["jtt"] = load_model(
            args.output_dir / "checkpoints" / f"jtt_factor_{args.upweight:g}_seed_{seed}.pt", device)

        for method, model in models.items():
            row = {"method": method, "seed": seed}
            for split, loader in loaders.items():
                metrics = evaluate(model, loader, device)
                row.update({f"{split}_{k}": metrics[k] for k in METRICS})
            row.update({f"test_{k}": v for k, v in compare(model, pairs_loader, bank, device).items()})
            rows.append(row)
            print(f"{method} seed={seed}: test worst={row['qmnist_test_worst_group_accuracy']:.4f} "
                  f"left flips={row['test_left_flips']:.3f} right flips={row['test_right_flips']:.3f}", flush=True)
        with (args.output_dir / "per_seed_results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    summary = {"config": {"left_skew": args.left_skew, "right_skew": args.right_skew,
                          "epochs": args.epochs, "jtt_upweight": args.upweight, "seeds": args.seeds},
               "jtt_error_groups": diagnostics, "methods": {}}
    keys = [k for k in rows[0] if k not in ("method", "seed")]
    for method in ("erm", "jtt"):
        chosen = [r for r in rows if r["method"] == method]
        summary["methods"][method] = {k: {"mean": float(np.mean([r[k] for r in chosen])),
                                          "std": float(np.std([r[k] for r in chosen], ddof=1))}
                                      for k in keys}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nEqual-strength shortcuts (both 95%), held-out QMNIST test, mean ± sample std over seeds")
    for method in ("erm", "jtt"):
        s = summary["methods"][method]
        fmt = lambda k: f"{s[k]['mean'] * 100:.1f} ± {s[k]['std'] * 100:.1f}"
        print(f"{method.upper():4} worst={fmt('qmnist_test_worst_group_accuracy')} "
              f"AC={fmt('qmnist_test_group_AC_accuracy')} CA={fmt('qmnist_test_group_CA_accuracy')} "
              f"left flips={fmt('test_left_flips')} right flips={fmt('test_right_flips')}")


if __name__ == "__main__":
    main()

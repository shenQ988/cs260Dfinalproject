"""Evaluate the final configuration of every method on the held-out QMNIST test.

No tuning happens here. The configurations were fixed earlier on the DebiAN
`valid` split (hard/random pruning at 50%, JTT weight 50, background
interventions), and this script only measures them on `qmnist_test`, which no
earlier step has seen. Build it first with `python make_qmnist_test.py`.

Checkpoints are read from the paths the earlier scripts save to. Those are
git-ignored (except ERM), so pass --retrain-missing to retrain any missing
model with the same code, the saved JTT error masks and the saved difficulty
scores. Retrained models go to outputs/qmnist_test/retrained/ and nothing
under outputs/erm, outputs/jtt, outputs/selection or outputs/interventions is
overwritten. Retrained models can differ slightly from the originals
(different hardware), so `valid` accuracy is reported next to the test accuracy
for comparison with the README.

It also runs a reconstruction check: QMNIST's copy of the 10k MNIST test digits
is colored with the exact per-image colors of DebiAN `valid`, and ERM accuracy
on it is compared with accuracy on `valid` itself. A small gap means QMNIST's
reconstructed pixels do not shift the results.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST, QMNIST

from make_qmnist_test import colorize, config_dir
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST
from train_erm import choose_device, evaluate

METHODS = ["erm", "hard", "random", "jtt", "left", "right", "both", "combined"]
LABELS = {
    "erm": "ERM",
    "hard": "Hard pruning 50%",
    "random": "Random pruning 50%",
    "jtt": "JTT weight 50",
    "left": "Left color randomized",
    "right": "Right color randomized",
    "both": "Both colors randomized",
    "combined": "JTT + both randomized",
}
METRICS = [
    "overall_accuracy",
    "balanced_group_accuracy",
    "worst_group_accuracy",
    *[f"group_{name}_accuracy" for name in GROUP_NAMES],
]


def checkpoint_path(method: str, seed: int) -> Path:
    if method == "erm":
        return Path(f"outputs/erm/checkpoints/erm_seed_{seed}.pt")
    if method == "jtt":
        return Path(f"outputs/jtt/checkpoints/jtt_factor_50_seed_{seed}.pt")
    if method in ("hard", "random"):
        return Path(f"outputs/selection/checkpoints/{method}_ratio_0.50_seed_{seed}.pt")
    return Path(f"outputs/interventions/checkpoints/{method}_seed_{seed}.pt")


def retrained_path(retrain_dir: Path, method: str, seed: int) -> Path:
    name = {
        "erm": f"erm_seed_{seed}.pt",
        "jtt": f"jtt_factor_50_seed_{seed}.pt",
        "hard": f"hard_ratio_0.50_seed_{seed}.pt",
        "random": f"random_ratio_0.50_seed_{seed}.pt",
    }.get(method, f"{method}_seed_{seed}.pt")
    return retrain_dir / "checkpoints" / name


def retrain(method: str, seed: int, retrain_dir: Path, train, valid, device) -> None:
    """Retrain one model with the original training code and saved masks."""
    common = argparse.Namespace(
        batch_size=512, num_workers=0, learning_rate=1e-3, epochs=5,
        output_dir=retrain_dir, jtt_dir=Path("outputs/jtt"),
    )
    if method == "erm":
        from train_erm import train_one_seed

        common.max_train_samples = None
        train_one_seed(common, seed, train, valid, device)
        (retrain_dir / f"history_seed_{seed}.json").unlink(missing_ok=True)
    elif method == "jtt":
        from jtt import train_jtt_model

        errors = np.load(f"outputs/jtt/errors_seed_{seed}.npy")
        train_jtt_model(common, train, valid, errors, 50.0, seed, device, save_checkpoint=True)
    elif method in ("hard", "random"):
        from data_selection import select_indices, train_selected

        difficulty = np.load("outputs/selection/difficulty.npy")
        targets = np.asarray(train.attrs)[:, 0]
        kept, _ = select_indices(targets, difficulty, 0.5, method, 2026)
        train_selected(common, train, valid, kept, method, 0.5, seed, device, save_checkpoint=True)
    else:
        from interventions import OriginalPairs, make_color_bank, train_condition

        raw = MNIST("data/original_mnist", train=True, download=False)
        pairs = OriginalPairs(train, raw)
        valid_loader = DataLoader(valid, batch_size=512, shuffle=False)
        train_condition(method, seed, pairs, valid_loader, make_color_bank(train), common, device)


def load(path: Path, device) -> torch.nn.Module:
    from interventions import load_model

    return load_model(path, device)


def reconstruction_check(valid: MultiColorMNIST, device, data_root: Path) -> dict:
    """ERM on DebiAN valid vs. the same images rebuilt from QMNIST pixels."""
    qmnist = QMNIST(data_root / "qmnist", what="test", download=True, compat=False)
    images = np.asarray(valid.images)
    rebuilt = MultiColorMNIST.__new__(MultiColorMNIST)
    rebuilt.images = colorize(
        qmnist.data[:10000].numpy(), images[:, 0, 0, :], images[:, 0, 27, :]
    )
    rebuilt.attrs = np.asarray(valid.attrs)
    if not np.array_equal(qmnist.targets[:10000, 0].numpy(), rebuilt.attrs[:, 0]):
        raise RuntimeError("QMNIST test10k labels do not match DebiAN valid")
    rows = {}
    for seed in (0, 1, 2):
        model = load(checkpoint_path("erm", seed), device)
        a = evaluate(model, DataLoader(valid, batch_size=1000), device)
        b = evaluate(model, DataLoader(rebuilt, batch_size=1000), device)
        rows[seed] = {
            metric: {"debian_valid": a[metric], "qmnist_rebuilt": b[metric]}
            for metric in ("overall_accuracy", "worst_group_accuracy")
        }
    return rows


def summarize(rows: list[dict], split: str) -> dict:
    out = {}
    for method in METHODS:
        chosen = [r for r in rows if r["method"] == method and r["split"] == split]
        if not chosen:
            continue
        out[method] = {}
        for metric in METRICS:
            values = np.array([r[metric] for r in chosen])
            out[method][metric] = {
                "mean": float(values.mean()),
                # Sample standard deviation (ddof=1) across seeds.
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "n_seeds": int(len(values)),
            }
    return out


def plot(summary: dict, path: Path) -> None:
    methods = [m for m in METHODS if m in summary["qmnist_test"]]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(11, 5))
    for offset, split, color in ((-0.2, "valid", "#9DB4CF"), (0.2, "qmnist_test", "#2F5D8A")):
        means = [summary[split][m]["worst_group_accuracy"]["mean"] * 100 for m in methods]
        stds = [summary[split][m]["worst_group_accuracy"]["std"] * 100 for m in methods]
        label = "DebiAN valid (used for tuning)" if split == "valid" else "QMNIST test (held out)"
        ax.bar(x + offset, means, 0.4, yerr=stds, capsize=3, color=color, label=label)
    ax.set_xticks(x, [LABELS[m] for m in methods], rotation=25, ha="right")
    ax.set_ylabel("Worst-group accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Worst-group accuracy: validation vs. held-out test (mean ± sample std, 3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out evaluation on QMNIST test")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qmnist_test"))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--retrain-missing", action="store_true")
    args = parser.parse_args()

    device = choose_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    retrain_dir = args.output_dir / "retrained"
    train = MultiColorMNIST(args.data_root, "train")
    valid = MultiColorMNIST(args.data_root, "valid")
    test = MultiColorMNIST(args.data_root, "qmnist_test")
    metadata = json.loads(
        (config_dir(args.data_root, 0.01, 0.05, 4) / "qmnist_test" / "metadata.json").read_text()
    )
    loaders = {
        "valid": DataLoader(valid, batch_size=1000),
        "qmnist_test": DataLoader(test, batch_size=1000),
    }

    rows = []
    sources = {}
    for method in args.methods:
        for seed in args.seeds:
            path = checkpoint_path(method, seed)
            source = "original"
            if not path.exists():
                path = retrained_path(retrain_dir, method, seed)
                source = "retrained"
                if not path.exists():
                    if not args.retrain_missing:
                        print(f"skip {method} seed={seed}: no checkpoint (use --retrain-missing)")
                        continue
                    print(f"retraining {method} seed={seed}", flush=True)
                    retrain(method, seed, retrain_dir, train, valid, device)
            sources[f"{method}_seed_{seed}"] = source
            model = load(path, device)
            for split, loader in loaders.items():
                metrics = evaluate(model, loader, device)
                rows.append({"method": method, "seed": seed, "split": split,
                             "checkpoint": source, **metrics})
            last = rows[-1]
            print(f"{method} seed={seed} ({source}) test worst={last['worst_group_accuracy']:.4f} "
                  f"overall={last['overall_accuracy']:.4f}", flush=True)
            with (args.output_dir / "per_seed_results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    summary = {
        "valid": summarize(rows, "valid"),
        "qmnist_test": summarize(rows, "qmnist_test"),
        "checkpoint_sources": sources,
        "test_set": metadata,
        "reconstruction_check": reconstruction_check(valid, device, args.data_root),
        "note": "Configurations were fixed on DebiAN valid; qmnist_test was used once, "
                "for this evaluation only. std is the sample standard deviation (ddof=1).",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary, args.output_dir / "valid_vs_test.png")

    print(f"\n{'Method':<24}{'valid worst':>14}{'test worst':>14}{'test overall':>15}{'test balanced':>15}")
    for method in METHODS:
        if method not in summary["qmnist_test"]:
            continue
        v, t = summary["valid"][method], summary["qmnist_test"][method]
        fmt = lambda s, k: f"{s[k]['mean'] * 100:.2f} ± {s[k]['std'] * 100:.2f}"
        print(f"{LABELS[method]:<24}{fmt(v, 'worst_group_accuracy'):>14}"
              f"{fmt(t, 'worst_group_accuracy'):>14}{fmt(t, 'overall_accuracy'):>15}"
              f"{fmt(t, 'balanced_group_accuracy'):>15}")


if __name__ == "__main__":
    main()

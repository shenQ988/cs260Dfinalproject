# Note, the tag [MORE_PRUNING] just denotes what I changed from data_selection.py

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.model import SmallCNN
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST, group_counts
from train_erm import choose_device, evaluate, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Class-balanced data selection experiment")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/selection_more_pruning"))  # [MORE_PRUNING]
    parser.add_argument("--erm-dir", type=Path, default=Path("outputs/erm"))
    parser.add_argument("--left-skew", type=float, default=0.01)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--severity", type=int, default=4)
    parser.add_argument("--score-epochs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    # numbers Figure 4 of Mulchandani and Kim 2025 https://openreview.net/pdf?id=Bk13Qfu8Ru
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.10, 0.25, 0.40, 0.50, 0.75, 0.90, 0.95, 0.97])  # [MORE_PRUNING]
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def train_scorer(
    dataset: MultiColorMNIST,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    num_workers: int,
) -> SmallCNN:
    set_seed(0)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(0),
    )
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        correct = 0
        seen = 0
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(1) == targets).sum().item())
            seen += targets.size(0)
        print(f"difficulty scorer epoch={epoch}/{epochs} train_acc={correct / seen:.4f}")
    return model


@torch.inference_mode()
def compute_difficulty(
    model: nn.Module,
    dataset: MultiColorMNIST,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    """Compute ||softmax(model(x)) - one_hot(y)||_2 for every sample."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    model.eval()
    scores = np.empty(len(dataset), dtype=np.float32)
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        probabilities = model(images).softmax(dim=1)
        one_hot = F.one_hot(targets, num_classes=10).float()
        difficulty = torch.linalg.vector_norm(probabilities - one_hot, ord=2, dim=1)
        scores[batch["index"].numpy()] = difficulty.cpu().numpy()
    return scores


def select_indices(
    targets: np.ndarray,
    difficulty: np.ndarray,
    prune_ratio: float,
    method: str,
    selection_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the requested fraction within every digit class."""
    if method not in {"hard", "easy", "random"}:  # [MORE_PRUNING]
        raise ValueError(f"Unknown selection method: {method}")
    if not 0 < prune_ratio < 1:
        raise ValueError("prune_ratio must be between 0 and 1")

    rng = np.random.default_rng(selection_seed)
    removed_parts = []
    for digit in range(10):
        class_indices = np.flatnonzero(targets == digit)
        remove_count = int(round(len(class_indices) * prune_ratio))
        if method == "hard":
            ranked = class_indices[np.argsort(difficulty[class_indices])[::-1]]
        elif method == "easy":  # [MORE_PRUNING]
            ranked = class_indices[np.argsort(difficulty[class_indices])]  # [MORE_PRUNING]
        else:
            ranked = rng.permutation(class_indices)
        removed_parts.append(ranked[:remove_count])

    removed = np.sort(np.concatenate(removed_parts))
    keep_mask = np.ones(len(targets), dtype=bool)
    keep_mask[removed] = False
    kept = np.flatnonzero(keep_mask)
    return kept, removed


def summarize_indices(dataset: MultiColorMNIST, indices: np.ndarray) -> dict[str, int]:
    attrs = np.asarray(dataset.attrs)[indices]
    left_aligned = attrs[:, 0] == attrs[:, 1]
    right_aligned = attrs[:, 0] == attrs[:, 2]
    groups = 2 * (~left_aligned).astype(np.int64) + (~right_aligned).astype(np.int64)
    return {name: int((groups == group).sum()) for group, name in enumerate(GROUP_NAMES)}


def train_selected(
    args: argparse.Namespace,
    train_dataset: MultiColorMNIST,
    valid_dataset: MultiColorMNIST,
    kept_indices: np.ndarray,
    method: str,
    ratio: float,
    seed: int,
    device: torch.device,
    save_checkpoint: bool,
) -> dict[str, float | int | str]:
    set_seed(seed)
    train_loader = DataLoader(
        Subset(train_dataset, kept_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    start = time.time()
    final_train_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        correct = 0
        seen = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(1) == targets).sum().item())
            seen += targets.size(0)
        final_train_accuracy = correct / seen

    metrics = evaluate(model, valid_loader, device)
    result: dict[str, float | int | str] = {
        "method": method,
        "prune_ratio": ratio,
        "seed": seed,
        "kept_samples": len(kept_indices),
        "train_accuracy": final_train_accuracy,
        "runtime_seconds": time.time() - start,
        **metrics,
    }
    print(
        f"method={method:>6} ratio={ratio:.2f} seed={seed} "
        f"train={final_train_accuracy:.4f} test={metrics['overall_accuracy']:.4f} "
        f"worst={metrics['worst_group_accuracy']:.4f}"
    )

    if save_checkpoint:
        checkpoint_dir = args.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": model.state_dict(), "selection": result},
            checkpoint_dir / f"{method}_ratio_{ratio:.2f}_seed_{seed}.pt",
        )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict]) -> dict[str, dict[str, float]]:
    metrics = [
        "overall_accuracy",
        "balanced_group_accuracy",
        "worst_group_accuracy",
        *[f"group_{name}_accuracy" for name in GROUP_NAMES],
    ]
    result = {}
    for metric in metrics:
        values = np.array([float(row[metric]) for row in rows])
        result[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return result


def plot_comparison(
    erm_summary: dict,
    hard_summary: dict,
    random_summary: dict,
    ratio: float,
    output_path: Path,
) -> None:
    metrics = [
        "overall_accuracy",
        "balanced_group_accuracy",
        "worst_group_accuracy",
        *[f"group_{name}_accuracy" for name in GROUP_NAMES],
    ]
    labels = ["Overall", "Balanced", "Worst", *GROUP_NAMES]
    summaries = [erm_summary, hard_summary, random_summary]
    names = ["ERM", f"Hard prune {ratio:.0%}", f"Random prune {ratio:.0%}"]
    colors = ["#4C78A8", "#E45756", "#72B7B2"]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, (name, summary, color) in enumerate(zip(names, summaries, colors)):
        means = [summary[metric]["mean"] for metric in metrics]
        stds = [summary[metric]["std"] for metric in metrics]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3, label=name, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Data selection versus ERM on Multi-Color MNIST")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# ---- [MORE_PRUNING] BEGIN added block: sweep plot ------------------------------
def plot_sweep(rows: list[dict], ratios: list[float], output_path: Path) -> None:
    metrics = [("overall_accuracy", "Overall"), ("balanced_group_accuracy", "Balanced group"),
               ("worst_group_accuracy", "Worst group (CC)")]
    styles = {"hard": ("#E45756", "Prune hardest"), "easy": ("#4C78A8", "Prune easiest"),
              "random": ("#72B7B2", "Prune random")}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True)
    for ax, (metric, title) in zip(axes, metrics):
        for method, (color, label) in styles.items():
            means, stds = [], []
            for r in ratios:
                vals = [float(x[metric]) for x in rows
                        if x["method"] == method and float(x["prune_ratio"]) == r]
                means.append(np.mean(vals)); stds.append(np.std(vals))
            ax.errorbar([100 * r for r in ratios], means, yerr=stds, marker="o",
                        capsize=3, color=color, label=label)
        ax.set_title(title); ax.set_xlabel("% of training data pruned")
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Accuracy (mean ± std over seeds)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Pruning hardest vs easiest vs random training examples (per digit class)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
# ---- [MORE_PRUNING] END added block ---------------------------------------------


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    print(f"device={device}")
    train_dataset = MultiColorMNIST(
        args.data_root, "train", args.left_skew, args.right_skew, args.severity
    )
    valid_dataset = MultiColorMNIST(
        args.data_root, "valid", args.left_skew, args.right_skew, args.severity
    )
    print(f"train_size={len(train_dataset)} groups={group_counts(train_dataset)}")

    scorer = train_scorer(
        train_dataset,
        device,
        args.score_epochs,
        args.batch_size,
        args.learning_rate,
        args.num_workers,
    )
    difficulty = compute_difficulty(
        scorer, train_dataset, device, args.batch_size, args.num_workers
    )
    np.save(args.output_dir / "difficulty.npy", difficulty)
    targets = np.asarray(train_dataset.attrs)[:, 0]

    group_difficulty = {}
    attrs = np.asarray(train_dataset.attrs)
    groups = 2 * (attrs[:, 0] != attrs[:, 1]).astype(int) + (attrs[:, 0] != attrs[:, 2]).astype(int)
    for group, name in enumerate(GROUP_NAMES):
        group_difficulty[name] = float(difficulty[groups == group].mean())
    print(f"mean difficulty by group={group_difficulty}")

    masks = {}
    selection_stats = {"group_mean_difficulty": group_difficulty, "selections": {}}
    screening_rows = []
    screen_seed = args.seeds[0]
    for ratio in args.ratios:
        for method in ("hard", "easy", "random"):  # [MORE_PRUNING]
            kept, removed = select_indices(
                targets, difficulty, ratio, method, args.selection_seed
            )
            masks[(method, ratio)] = kept
            key = f"{method}_{ratio:.2f}"
            selection_stats["selections"][key] = {
                "kept": summarize_indices(train_dataset, kept),
                "removed": summarize_indices(train_dataset, removed),
            }
            print(f"selection={key} removed_groups={summarize_indices(train_dataset, removed)}")
            screening_rows.append(
                train_selected(
                    args,
                    train_dataset,
                    valid_dataset,
                    kept,
                    method,
                    ratio,
                    screen_seed,
                    device,
                    save_checkpoint=False,
                )
            )

    write_csv(args.output_dir / "screening_results.csv", screening_rows)
    hard_rows = [row for row in screening_rows if row["method"] == "hard"]
    best_hard = max(hard_rows, key=lambda row: float(row["worst_group_accuracy"]))
    best_ratio = float(best_hard["prune_ratio"])
    print(f"best exploratory hard-pruning ratio={best_ratio:.2f}")

    central_rows = []
    for method in ("hard", "random"):
        kept = masks[(method, best_ratio)]
        # Reuse the screening result for the first seed, then run the remaining seeds.
        central_rows.append(
            next(
                row
                for row in screening_rows
                if row["method"] == method
                and float(row["prune_ratio"]) == best_ratio
                and int(row["seed"]) == screen_seed
            )
        )
        for seed in args.seeds[1:]:
            central_rows.append(
                train_selected(
                    args,
                    train_dataset,
                    valid_dataset,
                    kept,
                    method,
                    best_ratio,
                    seed,
                    device,
                    save_checkpoint=True,
                )
            )

    write_csv(args.output_dir / "central_results.csv", central_rows)
    hard_central = [row for row in central_rows if row["method"] == "hard"]
    random_central = [row for row in central_rows if row["method"] == "random"]
    hard_summary = aggregate(hard_central)
    random_summary = aggregate(random_central)
    with (args.erm_dir / "summary.json").open() as file:
        erm_summary = json.load(file)

    summary = {
        "best_exploratory_ratio": best_ratio,
        "hard": hard_summary,
        "random": random_summary,
        "erm": erm_summary,
        "selection_diagnostics": selection_stats,
        "note": "Ratio was screened on the evaluation split; use a separate validation split for confirmatory results.",
    }
    with (args.output_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    plot_comparison(
        erm_summary,
        hard_summary,
        random_summary,
        best_ratio,
        args.output_dir / "selection_vs_erm.png",
    )

    # ---- [MORE_PRUNING] BEGIN added block: run remaining seeds for every (method, ratio)
    all_rows = list(screening_rows)
    done = {(r["method"], float(r["prune_ratio"]), int(r["seed"])) for r in all_rows}
    done_rows = {(r["method"], float(r["prune_ratio"]), int(r["seed"])): r for r in central_rows}
    for ratio in args.ratios:
        for method in ("hard", "easy", "random"):
            for seed in args.seeds[1:]:
                if (method, ratio, seed) in done_rows:
                    all_rows.append(done_rows[(method, ratio, seed)])
                else:
                    all_rows.append(train_selected(args, train_dataset, valid_dataset,
                                                   masks[(method, ratio)], method, ratio,
                                                   seed, device, save_checkpoint=False))
    write_csv(args.output_dir / "sweep_results.csv", all_rows)
    plot_sweep(all_rows, list(args.ratios), args.output_dir / "pruning_sweep.png")
    # ---- [MORE_PRUNING] END added block

    print("\nCentral comparison (mean ± std across seeds):")
    for name, stats in (("ERM", erm_summary), ("Hard", hard_summary), ("Random", random_summary)):
        print(
            f"  {name:>6}: overall={stats['overall_accuracy']['mean']:.4f}±{stats['overall_accuracy']['std']:.4f} "
            f"balanced={stats['balanced_group_accuracy']['mean']:.4f}±{stats['balanced_group_accuracy']['std']:.4f} "
            f"worst={stats['worst_group_accuracy']['mean']:.4f}±{stats['worst_group_accuracy']['std']:.4f}"
        )


if __name__ == "__main__":
    main()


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
from torch.utils.data import DataLoader

from src.model import SmallCNN
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST, group_counts
from train_erm import choose_device, evaluate, set_seed


METRICS = [
    "overall_accuracy",
    "balanced_group_accuracy",
    "worst_group_accuracy",
    *[f"group_{name}_accuracy" for name in GROUP_NAMES],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute-matched Just Train Twice experiment")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/jtt"))
    parser.add_argument("--erm-dir", type=Path, default=Path("outputs/erm"))
    parser.add_argument("--selection-dir", type=Path, default=Path("outputs/selection"))
    parser.add_argument("--left-skew", type=float, default=0.01)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--severity", type=int, default=4)
    parser.add_argument("--identification-epochs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--upweight-factors", type=float, nargs="+", default=[5.0, 20.0, 50.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def make_loader(
    dataset: MultiColorMNIST,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )


def train_identification_model(
    args: argparse.Namespace,
    dataset: MultiColorMNIST,
    seed: int,
    device: torch.device,
) -> SmallCNN:
    set_seed(seed)
    loader = make_loader(dataset, args.batch_size, True, args.num_workers, seed)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.identification_epochs + 1):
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
        print(f"id_seed={seed} epoch={epoch}/{args.identification_epochs} train_acc={correct / seen:.4f}")
    return model


@torch.inference_mode()
def identify_errors(
    model: nn.Module,
    dataset: MultiColorMNIST,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    loader = make_loader(dataset, args.batch_size, False, args.num_workers, seed)
    errors = np.zeros(len(dataset), dtype=bool)
    model.eval()
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        predictions = model(images).argmax(1)
        errors[batch["index"].numpy()] = (predictions != targets).cpu().numpy()
    return errors


def error_group_counts(dataset: MultiColorMNIST, errors: np.ndarray) -> dict[str, int]:
    attrs = np.asarray(dataset.attrs)
    left_aligned = attrs[:, 0] == attrs[:, 1]
    right_aligned = attrs[:, 0] == attrs[:, 2]
    groups = 2 * (~left_aligned).astype(np.int64) + (~right_aligned).astype(np.int64)
    return {name: int(((groups == group) & errors).sum()) for group, name in enumerate(GROUP_NAMES)}


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    is_error: torch.Tensor,
    upweight_factor: float,
) -> torch.Tensor:
    losses = F.cross_entropy(logits, targets, reduction="none")
    weights = torch.where(
        is_error,
        torch.as_tensor(upweight_factor, device=losses.device, dtype=losses.dtype),
        torch.ones((), device=losses.device, dtype=losses.dtype),
    )
    return (losses * weights).sum() / weights.sum()


def train_jtt_model(
    args: argparse.Namespace,
    train_dataset: MultiColorMNIST,
    valid_dataset: MultiColorMNIST,
    errors: np.ndarray,
    factor: float,
    seed: int,
    device: torch.device,
    save_checkpoint: bool,
) -> dict[str, float | int]:
    set_seed(seed + 10_000)
    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers, seed + 10_000
    )
    valid_loader = make_loader(valid_dataset, args.batch_size, False, args.num_workers, seed)
    error_tensor = torch.from_numpy(errors)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start = time.time()
    final_train_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        correct = 0
        seen = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            is_error = error_tensor[batch["index"]].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = weighted_cross_entropy(logits, targets, is_error, factor)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(1) == targets).sum().item())
            seen += targets.size(0)
        final_train_accuracy = correct / seen

    metrics = evaluate(model, valid_loader, device)
    result: dict[str, float | int] = {
        "upweight_factor": factor,
        "seed": seed,
        "error_count": int(errors.sum()),
        "error_fraction": float(errors.mean()),
        "train_accuracy": final_train_accuracy,
        "runtime_seconds": time.time() - start,
        **metrics,
    }
    print(
        f"JTT factor={factor:>5g} seed={seed} errors={int(errors.sum())} "
        f"train={final_train_accuracy:.4f} test={metrics['overall_accuracy']:.4f} "
        f"worst={metrics['worst_group_accuracy']:.4f}"
    )
    if save_checkpoint:
        checkpoint_dir = args.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": model.state_dict(), "jtt": result},
            checkpoint_dir / f"jtt_factor_{factor:g}_seed_{seed}.pt",
        )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict]) -> dict[str, dict[str, float]]:
    summary = {}
    for metric in METRICS:
        values = np.array([float(row[metric]) for row in rows])
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def plot_comparison(
    erm: dict,
    hard_prune: dict,
    jtt: dict,
    factor: float,
    output_path: Path,
) -> None:
    labels = ["Overall", "Balanced", "Worst", *GROUP_NAMES]
    summaries = [erm, hard_prune, jtt]
    names = ["ERM", "Hard prune 50%", f"JTT weight {factor:g}"]
    colors = ["#4C78A8", "#E45756", "#59A14F"]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for position, (name, summary, color) in enumerate(zip(names, summaries, colors)):
        means = [summary[metric]["mean"] for metric in METRICS]
        stds = [summary[metric]["std"] for metric in METRICS]
        ax.bar(
            x + (position - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=name,
            color=color,
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("JTT versus ERM and hard-example pruning")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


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

    screen_seed = args.seeds[0]
    id_model = train_identification_model(args, train_dataset, screen_seed, device)
    screen_errors = identify_errors(
        id_model, train_dataset, args, screen_seed, device
    )
    np.save(args.output_dir / f"errors_seed_{screen_seed}.npy", screen_errors)
    diagnostics = {
        str(screen_seed): {
            "error_count": int(screen_errors.sum()),
            "error_fraction": float(screen_errors.mean()),
            "error_groups": error_group_counts(train_dataset, screen_errors),
        }
    }
    print(f"id_seed={screen_seed} error_groups={diagnostics[str(screen_seed)]['error_groups']}")

    screening_rows = []
    for factor in args.upweight_factors:
        screening_rows.append(
            train_jtt_model(
                args,
                train_dataset,
                valid_dataset,
                screen_errors,
                factor,
                screen_seed,
                device,
                save_checkpoint=True,
            )
        )
    write_csv(args.output_dir / "screening_results.csv", screening_rows)
    best_screen = max(screening_rows, key=lambda row: float(row["worst_group_accuracy"]))
    best_factor = float(best_screen["upweight_factor"])
    print(f"best exploratory JTT factor={best_factor:g}")

    central_rows = [best_screen]
    for seed in args.seeds[1:]:
        id_model = train_identification_model(args, train_dataset, seed, device)
        errors = identify_errors(id_model, train_dataset, args, seed, device)
        np.save(args.output_dir / f"errors_seed_{seed}.npy", errors)
        diagnostics[str(seed)] = {
            "error_count": int(errors.sum()),
            "error_fraction": float(errors.mean()),
            "error_groups": error_group_counts(train_dataset, errors),
        }
        print(f"id_seed={seed} error_groups={diagnostics[str(seed)]['error_groups']}")
        central_rows.append(
            train_jtt_model(
                args,
                train_dataset,
                valid_dataset,
                errors,
                best_factor,
                seed,
                device,
                save_checkpoint=True,
            )
        )
    write_csv(args.output_dir / "central_results.csv", central_rows)
    jtt_summary = aggregate(central_rows)

    with (args.erm_dir / "summary.json").open() as file:
        erm_summary = json.load(file)
    with (args.selection_dir / "summary.json").open() as file:
        hard_prune_summary = json.load(file)["hard"]

    summary = {
        "best_exploratory_upweight_factor": best_factor,
        "jtt": jtt_summary,
        "erm": erm_summary,
        "hard_prune": hard_prune_summary,
        "identification_diagnostics": diagnostics,
        "implementation_note": "Compute-matched weighted-loss JTT; each final model uses the same epochs and batches as ERM.",
        "validation_note": "Upweight factor was screened on the evaluation split; reserve a separate validation set for confirmatory results.",
    }
    with (args.output_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    plot_comparison(
        erm_summary,
        hard_prune_summary,
        jtt_summary,
        best_factor,
        args.output_dir / "jtt_vs_baselines.png",
    )

    print("\nCentral comparison (mean ± std across seeds):")
    for name, stats in (("ERM", erm_summary), ("Hard prune", hard_prune_summary), ("JTT", jtt_summary)):
        print(
            f"  {name:>10}: overall={stats['overall_accuracy']['mean']:.4f}±{stats['overall_accuracy']['std']:.4f} "
            f"balanced={stats['balanced_group_accuracy']['mean']:.4f}±{stats['balanced_group_accuracy']['std']:.4f} "
            f"worst={stats['worst_group_accuracy']['mean']:.4f}±{stats['worst_group_accuracy']['std']:.4f}"
        )


if __name__ == "__main__":
    main()


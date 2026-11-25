from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.model import SmallCNN
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST, group_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an ERM baseline on Multi-Color MNIST")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/erm"))
    parser.add_argument("--left-skew", type=float, default=0.01)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--severity", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    correct = torch.zeros(4, dtype=torch.long)
    total = torch.zeros(4, dtype=torch.long)
    total_loss = 0.0
    total_examples = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        groups = batch["group"]
        logits = model(images)
        predictions = logits.argmax(dim=1).cpu()
        total_loss += float(criterion(logits, targets).item())
        total_examples += targets.size(0)

        for group in range(4):
            mask = groups == group
            total[group] += mask.sum()
            correct[group] += ((predictions == targets.cpu()) & mask).sum()

    group_acc = correct.float() / total.clamp_min(1).float()
    metrics = {
        "loss": total_loss / total_examples,
        "overall_accuracy": float(correct.sum() / total.sum()),
        "balanced_group_accuracy": float(group_acc.mean()),
        "worst_group_accuracy": float(group_acc.min()),
    }
    metrics.update({f"group_{name}_accuracy": float(group_acc[i]) for i, name in enumerate(GROUP_NAMES)})
    metrics.update({f"group_{name}_count": int(total[i]) for i, name in enumerate(GROUP_NAMES)})
    return metrics


def train_one_seed(
    args: argparse.Namespace,
    seed: int,
    train_dataset: MultiColorMNIST,
    valid_dataset: MultiColorMNIST,
    device: torch.device,
) -> dict[str, float]:
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if args.max_train_samples is not None:
        indices = torch.randperm(len(train_dataset), generator=generator)[: args.max_train_samples]
        train_data = torch.utils.data.Subset(train_dataset, indices.tolist())
    else:
        train_data = train_dataset

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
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
    history = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_correct = 0
        train_seen = 0
        running_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * targets.size(0)
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_seen += targets.size(0)

        metrics = evaluate(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / train_seen,
            "train_accuracy": train_correct / train_seen,
            **metrics,
        }
        history.append(row)
        print(
            f"seed={seed} epoch={epoch:02d}/{args.epochs} "
            f"train_acc={row['train_accuracy']:.4f} "
            f"test_acc={row['overall_accuracy']:.4f} "
            f"worst={row['worst_group_accuracy']:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "seed": seed, "args": vars(args)},
        checkpoint_dir / f"erm_seed_{seed}.pt",
    )
    with (args.output_dir / f"history_seed_{seed}.json").open("w") as file:
        json.dump(history, file, indent=2, default=str)

    result = {"seed": seed, "runtime_seconds": time.time() - start_time, **history[-1]}
    return result


def save_summary(results: list[dict[str, float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_seed_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    metric_names = [
        "overall_accuracy",
        "balanced_group_accuracy",
        "worst_group_accuracy",
        *[f"group_{name}_accuracy" for name in GROUP_NAMES],
    ]
    summary = {}
    for metric in metric_names:
        values = np.array([float(result[metric]) for result in results])
        summary[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}

    with (output_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)

    labels = ["Overall", "Balanced", "Worst", *GROUP_NAMES]
    means = [summary[name]["mean"] for name in metric_names]
    stds = [summary[name]["std"] for name in metric_names]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color="#4C78A8")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("ERM baseline on Multi-Color MNIST (mean ± std across seeds)")
    ax.grid(axis="y", alpha=0.25)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.025, f"{mean:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "erm_results.png", dpi=180)
    plt.close(fig)

    print("\nFinal ERM summary (mean ± std):")
    for label, metric in zip(labels, metric_names):
        stats = summary[metric]
        print(f"  {label:>8}: {stats['mean']:.4f} ± {stats['std']:.4f}")


def main() -> None:
    args = parse_args()
    device = choose_device()
    print(f"device={device}")
    train_dataset = MultiColorMNIST(
        args.data_root, "train", args.left_skew, args.right_skew, args.severity
    )
    valid_dataset = MultiColorMNIST(
        args.data_root, "valid", args.left_skew, args.right_skew, args.severity
    )
    print(f"train_size={len(train_dataset)} groups={group_counts(train_dataset)}")
    print(f"test_size={len(valid_dataset)} groups={group_counts(valid_dataset)}")

    results = [
        train_one_seed(args, seed, train_dataset, valid_dataset, device)
        for seed in args.seeds
    ]
    save_summary(results, args.output_dir)


if __name__ == "__main__":
    main()


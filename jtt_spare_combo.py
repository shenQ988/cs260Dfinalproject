# ============================================================================
# JTT + SPARE combined. We reuse the functions from jtt.py and spare.py and
# only write the new glue here.
# ============================================================================
#
# JTT and SPARE both start the same way: train normally for a short time, then
# look at what the early model gets wrong or how it separates the data, and
# use that to focus on the minority groups. They differ in how they focus:
#
#   JTT   finds the training images the early model misclassifies and makes
#         them count more in the loss (weight --upweight-factor).
#   SPARE clusters each digit's last-layer outputs (silhouette analysis picks
#         the number of clusters) and draws images from small clusters more
#         often.
#
# Here we do both at once, from the same early model:
#
#   Stage 1: train with plain ERM for --separation-epochs (default 1).
#   Between the stages, from this one model, we
#     (a) mark the misclassified training images (the JTT error set), and
#     (b) cluster each digit and compute the SPARE sampling probabilities.
#   Stage 2: we keep training the same model for the remaining epochs, drawing
#     batches with the SPARE probabilities and weighting the loss of the
#     marked images by --upweight-factor, as JTT does.
#
# What stays the same as the originals:
#   - SPARE's clustering, silhouette rule and sampling probabilities
#     (imported from spare.py) and JTT's weighted loss (imported from jtt.py).
#   - Same epochs, batch size, Adam learning rate and seeds as ERM, JTT and
#     SPARE, and the same number of training steps as ERM.
#
# Choices that are ours, because neither paper covers the combination:
#   - We continue the Stage 1 model, as SPARE does, rather than retraining from
#     scratch, as JTT does. The JTT error set comes from the same Stage 1 model
#     that SPARE clusters, so there is no separate identification run.
#   - The upweight factor defaults to 5, the smallest value JTT screened,
#     because SPARE's resampling already shifts most draws to the minority
#     groups. We did not tune it. Try --upweight-factor 20 or 50 on valid.
#
#     python jtt_spare_combo.py
#     python jtt_spare_combo.py --upweight-factor 20
#     python jtt_spare_combo.py --eval-split qmnist_test --output-dir outputs/jtt_spare_combo_qmnist
# ============================================================================
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from jtt import METRICS, aggregate, error_group_counts, make_loader, weighted_cross_entropy, write_csv
from spare import (
    cluster_by_class,
    example_groups,
    group_recall,
    model_logits,
    sampling_mass,
    sampling_probabilities,
    train_epoch,
)
from src.model import SmallCNN
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST, group_counts
from train_erm import choose_device, evaluate, set_seed


# ----------------------------------------------------------------------------
# Section 1: Settings
# ----------------------------------------------------------------------------
# These are the knobs from spare.py, plus --upweight-factor from jtt.py (a
# single value here, since we do not screen). --spare-dir and --qmnist-summary
# only tell us where to find the saved SPARE, ERM and JTT numbers for the plot.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JTT + SPARE combined")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/jtt_spare_combo"))
    parser.add_argument("--erm-dir", type=Path, default=Path("outputs/erm"))
    parser.add_argument("--jtt-dir", type=Path, default=Path("outputs/jtt"))
    parser.add_argument("--spare-dir", type=Path, default=Path("outputs/spare"))
    parser.add_argument("--qmnist-summary", type=Path, default=Path("outputs/qmnist_test/summary.json"))
    parser.add_argument("--left-skew", type=float, default=0.01)
    parser.add_argument("--right-skew", type=float, default=0.05)
    parser.add_argument("--severity", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--separation-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-clusters", type=int, default=6)
    parser.add_argument("--silhouette-threshold", type=float, default=0.9)
    parser.add_argument("--low-silhouette-power", type=float, default=2.0)
    parser.add_argument("--upweight-factor", type=float, default=5.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-split", default="valid", choices=["valid", "qmnist_test"])
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Section 2: One epoch of Stage 2 training
# ----------------------------------------------------------------------------
# This is spare.py's train_epoch with one change: the loss is JTT's weighted
# cross-entropy, so the marked (misclassified-early) images count
# --upweight-factor times as much as the rest. Which images are marked comes
# from the Stage 1 model, and we look them up by each image's dataset index.
def train_epoch_weighted(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    error_tensor: torch.Tensor,
    factor: float,
    device: torch.device,
) -> float:
    model.train()
    correct = 0
    seen = 0
    for batch in loader:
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
    return correct / seen


# ----------------------------------------------------------------------------
# Section 3: One full run for one seed
# ----------------------------------------------------------------------------
#   Stage 1: ordinary shuffled ERM for --separation-epochs (spare.py's
#     train_epoch).
#   Between the stages: from the Stage 1 model's last-layer outputs we (a) mark
#     the images it misclassifies (the JTT error set), and (b) cluster each
#     digit and compute the SPARE sampling probabilities.
#   Stage 2: the same model and optimizer keep training on batches drawn with
#     the SPARE probabilities, with the JTT-weighted loss.
# Then we evaluate and save the clusters, the error set, the diagnostics and
# the model.
def run_combo(
    args: argparse.Namespace,
    train_dataset: MultiColorMNIST,
    eval_dataset: MultiColorMNIST,
    seed: int,
    device: torch.device,
) -> dict[str, float | int]:
    set_seed(seed)
    targets = np.asarray(train_dataset.attrs)[:, 0]
    groups = example_groups(train_dataset)
    shuffled_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    eval_loader = make_loader(eval_dataset, args.batch_size, False, args.num_workers, seed)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    start = time.time()

    for epoch in range(1, args.separation_epochs + 1):
        accuracy = train_epoch(model, shuffled_loader, optimizer, criterion, device)
        print(f"seed={seed} stage1 epoch={epoch}/{args.separation_epochs} train_acc={accuracy:.4f}")

    logits = model_logits(model, train_dataset, args, seed, device)
    errors = logits.argmax(1) != targets
    error_groups = error_group_counts(train_dataset, errors)
    cluster_ids, class_info = cluster_by_class(logits, targets, args, seed)
    probabilities = sampling_probabilities(cluster_ids, targets, class_info)
    mass = sampling_mass(probabilities, groups)
    recall = group_recall(cluster_ids, groups, targets)
    for info in class_info:
        print(
            f"seed={seed} digit={info['digit']} clusters={info['num_clusters']} "
            f"silhouette={info['silhouette']:.3f} power={info['sampling_power']:g} "
            f"sizes={info['cluster_sizes']}"
        )
    print(f"seed={seed} errors={int(errors.sum())} error_groups={error_groups}")
    print(f"seed={seed} expected sampling share by group: " + " ".join(
        f"{name}={mass[f'mass_{name}']:.3f}" for name in GROUP_NAMES
    ))
    print(f"seed={seed} cluster recall by group: " + " ".join(
        f"{name}={recall[f'recall_{name}']:.3f}" for name in GROUP_NAMES
    ))

    sampler = WeightedRandomSampler(
        torch.from_numpy(probabilities),
        num_samples=len(train_dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(seed + 10_000),
    )
    resampled_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    error_tensor = torch.from_numpy(errors)
    final_train_accuracy = accuracy
    for epoch in range(args.separation_epochs + 1, args.epochs + 1):
        final_train_accuracy = train_epoch_weighted(
            model, resampled_loader, optimizer, error_tensor, args.upweight_factor, device
        )
        print(f"seed={seed} stage2 epoch={epoch}/{args.epochs} train_acc={final_train_accuracy:.4f}")

    metrics = evaluate(model, eval_loader, device)
    result: dict[str, float | int] = {
        "seed": seed,
        "separation_epochs": args.separation_epochs,
        "upweight_factor": args.upweight_factor,
        "error_count": int(errors.sum()),
        "error_fraction": float(errors.mean()),
        "train_accuracy": final_train_accuracy,
        "runtime_seconds": time.time() - start,
        **mass,
        **recall,
        **metrics,
    }
    print(
        f"JTT+SPARE seed={seed} train={final_train_accuracy:.4f} "
        f"eval={metrics['overall_accuracy']:.4f} worst={metrics['worst_group_accuracy']:.4f}"
    )

    np.save(args.output_dir / f"clusters_seed_{seed}.npy", cluster_ids)
    np.save(args.output_dir / f"errors_seed_{seed}.npy", errors)
    with (args.output_dir / f"cluster_diagnostics_seed_{seed}.json").open("w") as file:
        json.dump({"clusters": class_info, "error_groups": error_groups}, file, indent=2)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "jtt_spare": result},
        checkpoint_dir / f"jtt_spare_combo_seed_{seed}.pt",
    )
    return result


# ----------------------------------------------------------------------------
# Section 4: Plot the combination next to the methods we already have
# ----------------------------------------------------------------------------
# Same bar chart as spare.py's, with a fourth color, because here we can show
# ERM, JTT, SPARE and the combination together.
def plot_comparison(summaries: dict[str, dict], output_path: Path) -> None:
    labels = ["Overall", "Balanced", "Worst", *GROUP_NAMES]
    colors = ["#4C78A8", "#59A14F", "#F58518", "#B279A2"]
    x = np.arange(len(labels))
    width = 0.8 / len(summaries)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for position, (name, summary) in enumerate(summaries.items()):
        means = [summary[metric]["mean"] for metric in METRICS]
        stds = [summary[metric]["std"] for metric in METRICS]
        offset = (position - (len(summaries) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=name,
               color=colors[position % len(colors)])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("JTT + SPARE versus ERM, JTT and SPARE")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Section 5: The full experiment
# ----------------------------------------------------------------------------
# The order things happen when we run the script:
#   a. Load the training data and the split we evaluate on.
#   b. Run the combination once per seed.
#   c. Save the per-seed table, the summary and the plot, and print the
#      combination next to ERM, JTT and SPARE when their saved summaries exist
#      for this split (valid: outputs/erm, outputs/jtt, outputs/spare;
#      qmnist_test: outputs/qmnist_test/summary.json and --spare-dir).
# As in spare.py, if we change --separation-epochs or --upweight-factor, we
# choose it on valid only and run qmnist_test once.
def load_saved_summaries(args: argparse.Namespace, suffix: str) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    if args.eval_split == "valid":
        paths = {"ERM": args.erm_dir / "summary.json", "JTT": args.jtt_dir / "summary.json"}
        for name, path in paths.items():
            if path.exists():
                with path.open() as file:
                    data = json.load(file)
                summaries[name] = data["jtt"] if name == "JTT" else data
    elif args.qmnist_summary.exists():
        with args.qmnist_summary.open() as file:
            saved = json.load(file)["qmnist_test"]
        summaries["ERM"] = saved["erm"]
        summaries["JTT"] = saved["jtt"]
    spare_path = args.spare_dir / f"summary{suffix}.json"
    if spare_path.exists():
        with spare_path.open() as file:
            summaries["SPARE"] = json.load(file)["spare"]
    return summaries


def main() -> None:
    args = parse_args()
    if not 1 <= args.separation_epochs < args.epochs:
        raise ValueError("--separation-epochs must be at least 1 and less than --epochs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.eval_split == "valid" else f"_{args.eval_split}"
    device = choose_device()
    print(f"device={device}")
    train_dataset = MultiColorMNIST(
        args.data_root, "train", args.left_skew, args.right_skew, args.severity
    )
    eval_dataset = MultiColorMNIST(
        args.data_root, args.eval_split, args.left_skew, args.right_skew, args.severity
    )
    print(f"train_size={len(train_dataset)} groups={group_counts(train_dataset)}")

    rows = [run_combo(args, train_dataset, eval_dataset, seed, device) for seed in args.seeds]
    write_csv(args.output_dir / f"per_seed_results{suffix}.csv", rows)
    combo_summary = aggregate(rows)
    diagnostics = {
        key: float(np.nanmean([row[key] for row in rows]))
        for key in rows[0]
        if key.startswith("mass_") or key.startswith("recall_")
    }

    summaries = load_saved_summaries(args, suffix)
    summaries["JTT+SPARE"] = combo_summary

    summary = {
        "eval_split": args.eval_split,
        "separation_epochs": args.separation_epochs,
        "upweight_factor": args.upweight_factor,
        "jtt_spare": combo_summary,
        "mean_sampling_share_and_recall_by_group": diagnostics,
        "implementation_note": (
            "SPARE's Stage 1 and clustering (Algorithm 1 of Yang et al. 2024) with the JTT "
            "weighted loss added in Stage 2. The JTT error set is the training images the Stage 1 "
            "model misclassifies; batches are drawn with the SPARE probabilities; the same model "
            "continues training. Adam, to match our ERM, JTT and SPARE runs."
        ),
        "validation_note": (
            "No hyperparameter was tuned on the evaluation split. The upweight factor was not "
            "tuned; if it is changed, choose it on valid and run qmnist_test once."
        ),
    }
    with (args.output_dir / f"summary{suffix}.json").open("w") as file:
        json.dump(summary, file, indent=2)
    plot_comparison(summaries, args.output_dir / f"jtt_spare_combo_vs_baselines{suffix}.png")

    print("\nCentral comparison (mean ± std across seeds):")
    for name, stats in summaries.items():
        print(
            f"  {name:>9}: overall={stats['overall_accuracy']['mean']:.4f}±{stats['overall_accuracy']['std']:.4f} "
            f"balanced={stats['balanced_group_accuracy']['mean']:.4f}±{stats['balanced_group_accuracy']['std']:.4f} "
            f"worst={stats['worst_group_accuracy']['mean']:.4f}±{stats['worst_group_accuracy']['std']:.4f}"
        )
    print("Mean expected sampling share by group: " + " ".join(
        f"{name}={diagnostics[f'mass_{name}']:.3f}" for name in GROUP_NAMES
    ))


if __name__ == "__main__":
    main()

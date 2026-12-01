# ============================================================================
# Testing SPARE on Multi-Color MNIST
# SPARE: SePArate early and REsample (Yang et al., AISTATS 2024)
# ============================================================================

# In our data, most training images are in the majority group (AA), where both
# background colors point to the right digit. A few are in minority groups
# (AC, CA, CC), where at least one color points to the wrong digit. The paper
# shows that a network trained on this data first learns the spurious feature
# (here, color). So after only a short bit of training, the network's outputs
# for majority images and minority images already look different, and we can
# tell them apart without using any group labels.

# Simplicity bias helps superior generalization performance of overparameterized 
# neural networks, but also makes them vulnerable to relying on spurious correlations. 
# → So we want to separate the majority groups exhibiting spurious correlation with a 
# class in the training data, from minority groups without the spurious correlation.

# SPARE (SePArate early and REsample) clusters the model’s output early in training and 
# leverages importance sampling based on inverse cluster sizes to mitigate spurious 
# correlations. And since it operates without a group-labeled validation data, 
# it can discover unknown spurious correlations.

# Our ERM model learns the two background colors first and the digit shape
# later. That means that after only a short bit of training, the model already
# behaves differently on images where the colors give away the answer than on
# images where they don't. SPARE uses that early behavior as a clue.

#   Stage 1 (find the groups early):
#     1. We train our model normally (plain ERM) for a short time.
#     2. We look at the model's raw outputs (the last linear layer) for every
#        training image, and cluster the images of each digit separately.
#     3. We let silhouette analysis choose how many clusters each digit gets.
#        It scores how tight and well separated the clusters are.
#
#   Stage 2 (resample):
#     4. Every image gets the weight 1 / (size of its cluster), so images in
#        small clusters (the minority groups) are drawn more often and images in
#        big clusters (the majority group) less often.
#     5. We keep training the same model on batches drawn with those weights.
#        The training set doesn't grow, so the training time stays the same.
#
# Choices inspired by Yang et al.:
#   - We cluster the last-layer outputs, not softmax probabilities (Appendix
#     E.3), with k-means (Section 5), separately for every class.
#   - The number of clusters per class comes from silhouette analysis (Section
#     5), with no tuning against group labels.
#   - The sampling probability is p_i = w_i^lambda / sum(w^lambda), where lambda
#     is set from the silhouette score: 1 when the score is at least 0.9,
#     otherwise 2 or 3 (Appendix E.2).
#   - Stage 2 continues from the same weights as Stage 1 (Algorithm 1), which is
#     why the paper reports a training time close to ERM (Table 7).
#
# Original choices to extend on the paper:
#   - The paper trains with SGD. We use Adam, the same as our ERM and JTT runs,
#     so the comparison stays fair.
#   - We try 2 to 6 clusters per class (--max-clusters). The paper doesn't give a range.
#   - Below a silhouette score of 0.9 the paper uses a power of "2 or 3" without
#     a rule, so we use 2 (--low-silhouette-power).
#   - We normalize the probabilities inside each class, then keep each class's
#     share of the data, so only the mix inside a class changes.
#   - The paper picks the group-separation epoch (T_init, 1 to 2 epochs) by the
#     recall of the clusters against group labels on a validation set. We
#     default to 1 epoch and print that recall as a diagnostic instead.

# ============================================================================
from __future__ import annotations

import argparse
import json
import time
import sklearn
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from jtt import METRICS, aggregate, make_loader, write_csv
from src.model import SmallCNN
from src.multicolor_mnist import GROUP_NAMES, MultiColorMNIST, group_counts
from train_erm import choose_device, evaluate, set_seed

NUM_CLASSES = 10


# ----------------------------------------------------------------------------
# Section 1: Settings
# ----------------------------------------------------------------------------
# What we can change from the command line. The defaults match ERM and JTT 
# (5 epochs, batch size 512, Adam at 1e-3, seeds 0 1 2), to
# keep the comparison fair. 

# The SPARE-specific knobs are how many of those epochs are
# Stage 1 (--separation-epochs), the range of cluster counts silhouette
# analysis may pick from (--max-clusters), and the two numbers that turn a
# silhouette score into a sampling power.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPARE: separate early and resample")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spare"))
    parser.add_argument("--erm-dir", type=Path, default=Path("outputs/erm"))
    parser.add_argument("--jtt-dir", type=Path, default=Path("outputs/jtt"))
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-split", default="valid", choices=["valid", "qmnist_test"])
    return parser.parse_args()

# ----------------------------------------------------------------------------
# Section 2: Which group is each training image really in?
# ----------------------------------------------------------------------------
# Each image has a digit, a left color label and a right color label. The left
# side is "aligned" when its color label equals the digit, and the same goes
# for the right side. That gives AA, AC, CA and CC (numbered 0 to 3). SPARE
# never sees these groups while it trains. We only compute them afterwards, to
# check what the clusters found.
def example_groups(dataset: MultiColorMNIST) -> np.ndarray:
    attrs = np.asarray(dataset.attrs)
    left_aligned = attrs[:, 0] == attrs[:, 1]
    right_aligned = attrs[:, 0] == attrs[:, 2]
    return 2 * (~left_aligned).astype(np.int64) + (~right_aligned).astype(np.int64)


# ----------------------------------------------------------------------------
# Section 3: One epoch of training, and reading the model's outputs
# ----------------------------------------------------------------------------
# train_epoch is ordinary training for one pass over whatever loader we give
# it. We use it for both stages: with a shuffled loader in Stage 1 and with
# the resampling loader in Stage 2.
#
# model_logits runs the model over every training image, in order and with no
# shuffling, and keeps the ten raw numbers from the last linear layer (before
# softmax). Those are what we cluster. We switch to eval mode so dropout is off.
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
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
    return correct / seen


@torch.inference_mode()
def model_logits(
    model: nn.Module,
    dataset: MultiColorMNIST,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    loader = make_loader(dataset, args.batch_size, False, args.num_workers, seed)
    logits = np.zeros((len(dataset), NUM_CLASSES), dtype=np.float32)
    model.eval()
    for batch in loader:
        logits[batch["index"].numpy()] = model(batch["image"].to(device)).cpu().numpy()
    return logits


# ----------------------------------------------------------------------------
# Section 4: Cluster each digit, and let silhouette analysis pick how many
# ----------------------------------------------------------------------------
# For one digit we try 2, 3, ... up to --max-clusters clusters with k-means.
# For each try we compute the silhouette score, which measures how close each
# image is to its own cluster compared with the nearest other cluster (1 is
# perfect, near 0 means overlapping). We keep the clustering with the best
# score. If a digit has too few images, or k-means cannot make two distinct
# clusters, we fall back to one cluster, which means ordinary sampling for that
# digit.
#
# cluster_by_class does this for all ten digits and gives every cluster its own
# id, so ids never collide across digits. It also records, per digit, how many
# clusters were chosen, the silhouette score, the sampling power that score
# leads to (1 if the score is at least the threshold, else the low power), and
# the cluster sizes.
def choose_clusters(
    points: np.ndarray,
    max_clusters: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    best_labels = np.zeros(len(points), dtype=np.int64)
    best_score = float("nan")
    for k in range(2, min(max_clusters, len(points) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(points)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(points, labels))
        if np.isnan(best_score) or score > best_score:
            best_labels, best_score = labels, score
    return best_labels, best_score


def cluster_by_class(
    logits: np.ndarray,
    targets: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, list[dict]]:
    cluster_ids = np.zeros(len(targets), dtype=np.int64)
    class_info = []
    offset = 0
    for digit in range(NUM_CLASSES):
        members = np.flatnonzero(targets == digit)
        if len(members) == 0:
            continue
        labels, score = choose_clusters(logits[members], args.max_clusters, seed + digit)
        cluster_ids[members] = offset + labels
        offset += int(labels.max()) + 1
        use_default = np.isnan(score) or score >= args.silhouette_threshold
        class_info.append({
            "digit": digit,
            "num_clusters": int(len(np.unique(labels))),
            "silhouette": score,
            "sampling_power": 1.0 if use_default else args.low_silhouette_power,
            "cluster_sizes": np.bincount(labels).tolist(),
        })
    return cluster_ids, class_info


# ----------------------------------------------------------------------------
# Section 5: Turn clusters into sampling probabilities
# ----------------------------------------------------------------------------
# This is the "resample" part. Inside each digit, every image gets
#     w_i = 1 / |V_(c,j)|        (the size of its cluster)
# and then the probability
#     p_i = w_i^lambda / sum over the digit of w^lambda
# where lambda is that digit's sampling power. A bigger lambda pushes even more
# sampling toward the small clusters. We then multiply each digit's
# probabilities by that digit's share of the training set, so we change the mix
# inside a digit but not how often each digit appears.
#
# Two diagnostics use the true groups, only to look at the result:
#   - sampling_mass: the fraction of draws we expect from AA, AC, CA and CC.
#     Compare it with the real group sizes to see whether SPARE upsampled the
#     minority groups.
#   - group_recall: for each true group, how much of it (summed over digits)
#     lands in the single best-matching cluster of its digit. The paper tunes
#     the separation epoch with a recall like this. A group that is the only
#     cluster in its digit gets recall 1 automatically, so we read it
#     together with the sampling mass.
def sampling_probabilities(
    cluster_ids: np.ndarray,
    targets: np.ndarray,
    class_info: list[dict],
) -> np.ndarray:
    sizes = np.bincount(cluster_ids)
    probabilities = np.zeros(len(targets), dtype=np.float64)
    for info in class_info:
        members = np.flatnonzero(targets == info["digit"])
        weights = (1.0 / sizes[cluster_ids[members]]) ** info["sampling_power"]
        probabilities[members] = weights / weights.sum() * len(members) / len(targets)
    return probabilities


def sampling_mass(probabilities: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    return {
        f"mass_{name}": float(probabilities[groups == group].sum())
        for group, name in enumerate(GROUP_NAMES)
    }


def group_recall(
    cluster_ids: np.ndarray,
    groups: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    recall = {}
    for group, name in enumerate(GROUP_NAMES):
        in_group = groups == group
        total = int(in_group.sum())
        if total == 0:
            recall[f"recall_{name}"] = float("nan")
            continue
        captured = 0
        for digit in range(NUM_CLASSES):
            chosen = in_group & (targets == digit)
            if chosen.any():
                captured += int(np.bincount(cluster_ids[chosen]).max())
        recall[f"recall_{name}"] = captured / total
    return recall


# ----------------------------------------------------------------------------
# Section 6: One full SPARE run for one seed
# ----------------------------------------------------------------------------
# This is Algorithm 1 from start to finish.
#   Stage 1: we train with ordinary shuffled batches for --separation-epochs.
#   Between the stages: we read the model's outputs, cluster each digit, pick
#     cluster counts by silhouette, and compute the sampling probabilities.
#   Stage 2: with the same model and the same optimizer (we do not start over),
#     we train the remaining epochs, drawing batches with those probabilities.
#     Each epoch draws as many images as there are training images, so the total
#     number of training steps equals ERM's.
# Then we evaluate, save the clusters, the diagnostics and the model.
def run_spare(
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
    final_train_accuracy = accuracy
    for epoch in range(args.separation_epochs + 1, args.epochs + 1):
        final_train_accuracy = train_epoch(model, resampled_loader, optimizer, criterion, device)
        print(f"seed={seed} stage2 epoch={epoch}/{args.epochs} train_acc={final_train_accuracy:.4f}")

    metrics = evaluate(model, eval_loader, device)
    result: dict[str, float | int] = {
        "seed": seed,
        "separation_epochs": args.separation_epochs,
        "train_accuracy": final_train_accuracy,
        "runtime_seconds": time.time() - start,
        **mass,
        **recall,
        **metrics,
    }
    print(
        f"SPARE seed={seed} train={final_train_accuracy:.4f} "
        f"eval={metrics['overall_accuracy']:.4f} worst={metrics['worst_group_accuracy']:.4f}"
    )

    np.save(args.output_dir / f"clusters_seed_{seed}.npy", cluster_ids)
    with (args.output_dir / f"cluster_diagnostics_seed_{seed}.json").open("w") as file:
        json.dump(class_info, file, indent=2)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "spare": result},
        checkpoint_dir / f"spare_seed_{seed}.pt",
    )
    return result


# ----------------------------------------------------------------------------
# Section 7: Plot SPARE next to the methods we already have
# ----------------------------------------------------------------------------
# We draw one bar chart with the overall, balanced and worst-group accuracy and
# the four group accuracies, with error bars across seeds. ERM and JTT are
# included when their saved summaries exist.
def plot_comparison(summaries: dict[str, dict], output_path: Path) -> None:
    labels = ["Overall", "Balanced", "Worst", *GROUP_NAMES]
    colors = ["#4C78A8", "#59A14F", "#F58518"]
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
    ax.set_title("SPARE versus ERM and JTT")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Section 8: The full experiment
# ----------------------------------------------------------------------------
# This is the order things happen when we run the script:
#   a. Load the training data and the split we evaluate on.
#   b. Run SPARE once per seed. There is no screening step, because silhouette
#      analysis chooses the cluster counts and sampling powers by itself.
#   c. Save the per-seed table, the summary and the plot, and print SPARE next
#      to ERM and JTT. ERM and JTT numbers are only shown for the valid split,
#      because that is where they were computed.
# If we change --separation-epochs, we choose it on valid only. A final run on
# qmnist_test should use the value we already picked.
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

    rows = [run_spare(args, train_dataset, eval_dataset, seed, device) for seed in args.seeds]
    write_csv(args.output_dir / f"per_seed_results{suffix}.csv", rows)
    spare_summary = aggregate(rows)
    diagnostics = {
        key: float(np.nanmean([row[key] for row in rows]))
        for key in rows[0]
        if key.startswith("mass_") or key.startswith("recall_")
    }

    summaries: dict[str, dict] = {}
    if args.eval_split == "valid":
        erm_path = args.erm_dir / "summary.json"
        jtt_path = args.jtt_dir / "summary.json"
        if erm_path.exists():
            with erm_path.open() as file:
                summaries["ERM"] = json.load(file)
        if jtt_path.exists():
            with jtt_path.open() as file:
                summaries["JTT"] = json.load(file)["jtt"]
    summaries["SPARE"] = spare_summary

    summary = {
        "eval_split": args.eval_split,
        "separation_epochs": args.separation_epochs,
        "spare": spare_summary,
        "mean_sampling_share_and_recall_by_group": diagnostics,
        "implementation_note": (
            "SPARE following Algorithm 1 of Yang et al. 2024: ERM for the separation epochs, "
            "per-digit k-means on last-layer outputs with the cluster count chosen by silhouette "
            "analysis, p_i proportional to (1 / cluster size)^lambda with lambda from the "
            "silhouette score, then the same model continues on resampled batches. Adam instead "
            "of the paper's SGD, to match our ERM and JTT runs."
        ),
        "validation_note": (
            "No hyperparameter was tuned on the evaluation split. The separation epoch defaults "
            "to 1; if it is changed, choose it on valid and run qmnist_test once."
        ),
    }
    with (args.output_dir / f"summary{suffix}.json").open("w") as file:
        json.dump(summary, file, indent=2)
    plot_comparison(summaries, args.output_dir / f"spare_vs_baselines{suffix}.png")

    print("\nCentral comparison (mean ± std across seeds):")
    for name, stats in summaries.items():
        print(
            f"  {name:>6}: overall={stats['overall_accuracy']['mean']:.4f}±{stats['overall_accuracy']['std']:.4f} "
            f"balanced={stats['balanced_group_accuracy']['mean']:.4f}±{stats['balanced_group_accuracy']['std']:.4f} "
            f"worst={stats['worst_group_accuracy']['mean']:.4f}±{stats['worst_group_accuracy']['std']:.4f}"
        )
    print("Mean expected sampling share by group: " + " ".join(
        f"{name}={diagnostics[f'mass_{name}']:.3f}" for name in GROUP_NAMES
    ))


if __name__ == "__main__":
    main()
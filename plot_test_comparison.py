# ============================================================================
# Plot ERM, JTT and SPARE together on the held-out QMNIST test set
# ============================================================================
#
# Our SPARE test run only drew SPARE's bars, because spare.py only puts ERM and
# JTT next to SPARE for the validation split. But ERM and JTT were already
# scored on the QMNIST test set by evaluate_qmnist_test.py. So here we just
# read the numbers that are already saved and draw one chart with all three.
# We do not train or evaluate anything, and nothing touches the test set again.
#
#     python plot_test_comparison.py
# ============================================================================
from __future__ import annotations

import argparse
import json
from pathlib import Path

from spare import plot_comparison


# ----------------------------------------------------------------------------
# Section 1: Settings
# ----------------------------------------------------------------------------
# We need three paths: the summary our SPARE test run wrote, the summary that
# evaluate_qmnist_test.py wrote for ERM and JTT, and where to save the figure.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ERM, JTT and SPARE on QMNIST test")
    parser.add_argument(
        "--spare-summary", type=Path,
        default=Path("outputs/spare_qmnist/summary_qmnist_test.json"),
    )
    parser.add_argument(
        "--qmnist-summary", type=Path, default=Path("outputs/qmnist_test/summary.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/spare_qmnist/spare_vs_baselines_qmnist_test_all.png"),
    )
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Section 2: Read the saved numbers and draw the chart
# ----------------------------------------------------------------------------
# We pull ERM and JTT from the "qmnist_test" part of the group's summary (the
# "valid" part holds the validation numbers, which we do not want here) and
# SPARE from our own test summary. Then we reuse the same bar chart as
# spare.py, so the figure looks like our validation one.
#
# One thing to remember when we read the error bars: the group's ERM and JTT
# summary uses the sample standard deviation (divide by n - 1), while
# spare.py's summary uses the population one (divide by n). With 3 seeds the
# SPARE bars are therefore a little narrower than they would be on the same
# basis.
def main() -> None:
    args = parse_args()
    with args.qmnist_summary.open() as file:
        group_results = json.load(file)["qmnist_test"]
    with args.spare_summary.open() as file:
        spare_summary = json.load(file)["spare"]

    summaries = {
        "ERM": group_results["erm"],
        "JTT": group_results["jtt"],
        "SPARE": spare_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(summaries, args.output)

    print("QMNIST test (mean ± std across seeds):")
    for name, stats in summaries.items():
        print(
            f"  {name:>6}: overall={stats['overall_accuracy']['mean']:.4f}±{stats['overall_accuracy']['std']:.4f} "
            f"balanced={stats['balanced_group_accuracy']['mean']:.4f}±{stats['balanced_group_accuracy']['std']:.4f} "
            f"worst={stats['worst_group_accuracy']['mean']:.4f}±{stats['worst_group_accuracy']['std']:.4f}"
        )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()

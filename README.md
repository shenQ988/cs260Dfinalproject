# Multiple Spurious Shortcuts: Experimental Project

> **Research status:** All reported evaluation results are exploratory. The
> official `valid` split was already used to choose the hard-pruning ratio and
> JTT weight. It is not an untouched test set. A new independent test set is
> needed for a confirmatory result.

This folder contains the shared Multi-Color MNIST loader, baseline CNN, ERM
training loop, checkpoints, and four-group evaluation for the CS 260D project.

## Dataset

The official DebiAN Multi-Color MNIST release is expected at:

```text
data/multi_color_mnist/ColoredMNIST-SkewedA0.01-SkewedB0.05-Severity4/
```

This configuration makes left color 99% correlated and right color 95%
correlated with the digit in training. The official validation/test split makes
both color labels independent of the digit.

## Setup and run

```bash
source .venv/bin/activate
pytest -q
python train_erm.py --epochs 5 --seeds 0 1 2
```

For a quick smoke test:

```bash
python train_erm.py --epochs 1 --seeds 0 --max-train-samples 2048 --output-dir outputs/smoke
```

Final artifacts are written to `outputs/erm/`, including per-seed histories,
model checkpoints, `summary.json`, and `erm_results.png`.

## ERM baseline result

The initial baseline used 5 epochs, batch size 512, Adam with learning rate
0.001, and seeds 0, 1, and 2. Mean final training accuracy was 99.57%.

| Metric | Mean accuracy | Standard deviation |
|---|---:|---:|
| Overall test | 30.97% | 2.61% |
| Balanced four-group average | 73.26% | 1.45% |
| Worst group | 17.46% | 2.93% |
| AA: both shortcuts aligned | 100.00% | 0.00% |
| AC: left aligned, right conflicting | 97.89% | 0.33% |
| CA: left conflicting, right aligned | 77.69% | 2.89% |
| CC: both shortcuts conflicting | 17.46% | 2.93% |

The model performs nearly perfectly when the stronger left-color shortcut is
aligned, but collapses when both shortcuts conflict. The difference between AC
and CA also indicates that ERM relies more heavily on the 99%-correlated left
color than on the 95%-correlated right color.

## Person 2: data selection

`data_selection.py` trains an early model, computes each sample's difficulty as
the L2 distance between its predicted probability vector and one-hot label, and
removes the hardest 10%, 25%, or 50% within every digit class. It also runs a
class-balanced random-removal control with exactly the same data budget.

```bash
python data_selection.py
```

The script screens the three ratios with one seed, then evaluates the best
hard-pruning ratio and its random control with three seeds. This ratio screening
is exploratory because the official release has no separate validation split;
the final project should reserve a validation subset before confirmatory runs.

### Data-selection result

The 50% ratio was the least harmful hard-pruning setting in the exploratory
screen. The central three-seed comparison was:

| Method | Overall accuracy | Balanced group accuracy | Worst-group accuracy |
|---|---:|---:|---:|
| ERM | 30.97% ± 2.61% | 73.26% ± 1.45% | 17.46% ± 2.93% |
| Hard pruning 50% | 17.35% ± 0.54% | 52.63% ± 0.34% | 8.86% ± 0.93% |
| Random pruning 50% | 24.47% ± 2.17% | 66.24% ± 2.23% | 11.96% ± 1.89% |

Naive hard-example pruning does not improve this benchmark. Early-model
difficulty is strongly confounded by shortcut conflict: mean difficulty rises
from 0.0047 for AA to 0.2052 for AC, 0.8268 for CA, and 1.2624 for CC. As a
result, 50% hard pruning removes every CA and CC counterexample and leaves a
training set containing 29,953 AA, 47 AC, 0 CA, and 0 CC samples. The selected
set is therefore more shortcut-aligned than the original data, explaining why
it performs worse than both ERM and random pruning.

## JTT: upweight early mistakes

`jtt.py` implements a compute-matched version of Just Train Twice. It trains an
identification model for one epoch, marks the training examples it gets wrong,
then trains a new model from scratch while giving those examples more loss
weight. Unlike hard pruning, JTT keeps all training examples.

```bash
python jtt.py
```

The script screens weights 5, 20, and 50, evaluates the selected weight across
three seeds, saves model checkpoints, and produces `outputs/jtt/jtt_vs_baselines.png`.

### JTT result

Weight 50 was the best of the three exploratory settings. The three-seed result
was:

| Method | Overall | Balanced groups | Worst group |
|---|---:|---:|---:|
| ERM | 30.97% ± 2.61% | 73.26% ± 1.45% | 17.46% ± 2.93% |
| Hard pruning 50% | 17.35% ± 0.54% | 52.63% ± 0.34% | 8.86% ± 0.93% |
| JTT weight 50 | 40.98% ± 0.78% | 75.49% ± 0.55% | 30.25% ± 0.88% |

JTT selected roughly 1% of training examples as early mistakes. Almost all of
them were shortcut-conflicting examples, so upweighting them improved both
overall and worst-group performance. The per-group change also reveals a
shortcut substitution effect:

| Group | ERM | JTT |
|---|---:|---:|
| AA | 100.00% | 100.00% |
| AC: left aligned, right conflicting | 97.89% | 79.04% |
| CA: left conflicting, right aligned | 77.69% | 92.66% |
| CC: both conflicting | 17.46% | 30.25% |

ERM had higher AC than CA accuracy, while JTT reversed this gap and improved
accuracy when both shortcuts conflict. These group differences are consistent
with a shift in reliance, but they alone do not prove it: groups may differ in
other characteristics. The paired color-change analysis below is a more direct
diagnostic.

The factor was screened on the evaluation split for this preliminary result. A
separate validation split should be used before reporting confirmatory results.

## Persons 3–5: interventions, pruning and analysis

`interventions.py` trains four conditions for three seeds: randomize the left
background, the right background, both backgrounds, or both backgrounds plus
JTT weight 50 on the original early-error set. Colors are sampled independently
and uniformly over the ten color labels from the training image color bank.
On every training presentation the selected side(s) are randomized; the draw
may happen to equal the original color. The other side remains unchanged.

The script pairs each released image with its original MNIST digit in dataset
order, verifies all labels, and uses the dataset generator's additive clipped
color construction. The reconstruction test verifies example pixels, not only
labels. Original MNIST is a separate download, not an independent test set.
The five-epoch final models have the same architecture, optimizer, batch size,
and epochs as ERM. JTT and the combined condition also require the separate
one-epoch identification pass, so their total compute is greater than ERM.

```bash
source .venv/bin/activate
python -c 'from torchvision.datasets import MNIST; MNIST("data/original_mnist", train=True, download=True); MNIST("data/original_mnist", train=False, download=True)'
python -m pytest -q
python interventions.py
python counterfactual.py
python show_interventions.py
```

`interventions.py` expects the three saved JTT error masks and ERM/JTT models
from the preceding steps. It also evaluates global unstructured magnitude
pruning of convolutional and linear weights at 30%, 50%, and 70%, with no
fine-tuning. Biases are not pruned. A zeroed dense tensor is not automatically
smaller or faster in real deployment; sparse hardware and storage are needed
to realize those benefits.

### Three-seed exploratory results

| Training condition | Overall accuracy | Balanced group accuracy | Worst-group accuracy |
|---|---:|---:|---:|
| ERM | 30.97% ± 2.61 | 73.26% ± 1.45 | 17.46% ± 2.93 |
| JTT | 40.98% ± 0.78 | 75.49% ± 0.55 | 30.25% ± 0.88 |
| Left color randomized | 75.73% ± 1.04 | 86.84% ± 0.53 | 72.86% ± 1.17 |
| Right color randomized | 34.53% ± 4.41 | 63.84% ± 2.53 | 27.15% ± 4.86 |
| Both colors randomized | 97.09% ± 0.08 | 97.23% ± 0.08 | 96.63% ± 0.45 |
| JTT plus both randomized | 94.77% ± 0.24 | 94.83% ± 0.30 | 93.48% ± 1.06 |

Numbers are mean ± population standard deviation over seeds 0, 1, 2. The
worst-group metric takes the minimum of the four pooled group accuracies within
each seed before averaging. The smallest evaluation group has 100 examples.

At 50% weight sparsity without fine-tuning, worst-group accuracy is 17.89% ±
3.02 for ERM, 30.70% ± 1.02 for JTT, 96.88% ± 0.10 for both-color training,
and 93.15% ± 1.01 for the combined model. This demonstrates that the measured
robustness is largely retained at this sparsity in this small CNN; it does not
establish an actual speed-up or imply that pruning caused the tiny improvement.

The combined model underperforms both-color randomization in these runs. One
possible explanation is that emphasizing original early mistakes is less useful
after background randomization, but a controlled weight ablation is needed to
establish why. Different sample weighting and initialization are also relevant.

`counterfactual.py` tests the same evaluation image under new random left/right
colors and reports how frequently the predicted digit changes. Random draws may
reuse the original color, so this is a sensitivity measure under the specified
replacement distribution, not a guarantee of invariance. `outputs/interventions/`
contains per-seed CSVs, summaries, checkpoints, and figures. See
`PROJECT_STORY.md` for the presentation narrative and limitations.


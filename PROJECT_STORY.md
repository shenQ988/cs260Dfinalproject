# When Models Have More Than One Shortcut

## The story

Models can get excellent training accuracy by learning shortcuts instead of the
digit. When more than one shortcut exists, reducing a model's dependence on one
may leave another available. Our project asks how data selection, background
randomization, and weight pruning affect that problem.

We use DebiAN's Multi-Color MNIST: a digit is shown on a left-color and a
right-color background. The left color matches the digit in approximately 99%
of training examples, and the right color in approximately 95%. The official
validation images have independently assigned colors. AA, AC, CA, and CC tell
us whether each side is aligned (A) or conflicting (C) with the digit.

Our project contribution is the controlled combination and measurement of these
existing ideas, not an invention of JTT, MNIST, or magnitude pruning.

1. **Deleting hard examples hurt.** The 50% hard-deletion method removed every
   CA and CC training example, including the counterexamples most useful for
   challenging the shortcuts. Worst-group accuracy dropped from 17.46% for ERM
   to 8.86%.
2. **Emphasizing errors helped, but sensitivity moved.** Weighted-loss JTT kept
   all examples and upweighted early mistakes. Its worst-group accuracy rose to
   30.25%. In a paired color-change test, changing only the left background
   changed ERM's prediction on 67.52% of images and JTT's on 42.09%; changing
   only the right background changed them on 42.80% and 53.29%, respectively.
   This pattern supports the hypothesis that reliance shifted toward the right
   shortcut. These rates depend on the random color replacement distribution,
   which can occasionally choose the original color.
3. **Intervening on both backgrounds helped most in this setup.** Training with
   left-only randomization achieved 72.86% worst-group accuracy, right-only
   27.15%, and both sides 96.63%. The both-side model's prediction changed on
   only 1.06% and 1.15% of examples when the left and right colors were changed,
   respectively. Digit shape was reconstructed from original MNIST pixels.
4. **Adding methods is not automatically better.** JTT plus both-side
   randomization reached 93.48%, below both-side randomization alone. This is an
   empirical result for weight 50, not proof of the mechanism or a general
   rejection of combining methods. Test additional weights and controls.
5. **Pruning largely preserved the trained behavior.** One-shot global
   magnitude pruning of 50% of convolution and linear weights, with no
   fine-tuning, gave 17.89% worst-group accuracy for ERM and 96.88% for the
   both-side model. The small differences from dense models need not mean
   pruning improved robustness. Zeros in a dense tensor do not guarantee a
   speed or storage reduction.

All percentages are means over three seeds. The primary results and standard
deviations are in `outputs/interventions/summary.json`; paired-test values are
in `outputs/interventions/counterfactual_summary.json`. Each seed's worst-group
score is its minimum across four groups; the reported number averages those
three minima, which can come from different groups.

## A 10-minute presentation for five people

This is a suggested speaking division, not a claim about who performed the work.
Each person should understand the entire project because the course assesses
individual understanding.

| Speaker | Approximate time | Slides | Explain |
|---|---:|---|---|
| 1 | 2 min | 1–3 | Motivation, two shortcuts, dataset, four groups |
| 2 | 2 min | 4–5 | ERM, hard deletion, JTT, why rare cases matter |
| 3 | 2 min | 6–8 | Real intervention images, prior work, left/right/both results |
| 4 | 2 min | 9–10 | Paired color-change test, shortcut shift, pruning |
| 5 | 2 min | 11–12 | Limitations, future experiments, conclusions |

## Questions the group should be ready to answer

**Why is overall accuracy lower than balanced group accuracy?** The official
validation split has 100 AA, 900 AC, 904 CA, and 8,096 CC images. Overall
accuracy weights each image equally, while balanced group accuracy averages the
four group accuracies equally. They answer different questions.

**Why did JTT help?** The early model's errors were enriched for conflicting
color cases. Giving those examples more loss weight can counter training-set
imbalance. This is a plausible interpretation supported by error counts, not a
proof that every error is useful or that JTT eliminates shortcuts.

**Why is the combined model worse?** We do not yet know. Weighting the original
errors may become less helpful after randomizing colors, but different training
weights also change optimization. Compare several preselected weights, a matched
random weighting control, and compute budgets before making a causal claim.

**Does pruning make the model faster?** We did not measure speed. We set small
weights to zero in an ordinary dense model and evaluated it immediately.
Real compression and acceleration require appropriate sparse formats and
runtime support and must be measured independently.

**Is the result a final test?** No. Earlier experiments selected JTT weight and
hard-deletion ratio using the entire official validation set. All reported
results should be called exploratory. Splitting that same set afterward cannot
undo previous exposure. Reserve genuinely fresh examples for final evaluation,
and tune using an independent validation set.

**What can be improved?** Add per-digit-by-group evaluation, uncertainty across
more seeds and examples, a fresh evaluation set, more realistic datasets, a
stronger architecture, JTT-weight and random-weight controls, and pruning with
matched fine-tuning. Measure actual model size and inference latency if claiming
compression. Check the effect of randomizing a partial rather than all training
backgrounds.

## Related work

- Li, Hoogs and Xu, *Discover and Mitigate Unknown Biases with Debiasing
  Alternate Networks* (ECCV 2022): introduced Multi-Color MNIST and a method for
  discovering unknown biases. <https://github.com/zhihengli-UR/DebiAN>
- Liu et al., *Just Train Twice* (ICML 2021): uses early mistakes to construct
  an upweighted set without training-group labels.
  <https://proceedings.mlr.press/v139/liu21f.html>
- Tran et al., *Pruning Has a Disparate Impact on Model Accuracy* (NeurIPS 2022):
  studies unequal effects of pruning across groups.
  <https://proceedings.neurips.cc/paper_files/paper/2022/file/7087c949df293f13c0052ac825936e6f-Paper-Conference.pdf>

The course guidelines request a one-page summary and a 10-minute presentation.
The generated summary is `output/pdf/one_page_project_summary.pdf`; check names,
team details, deadlines and course submission requirements before turning it in.

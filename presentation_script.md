# Presentation Script: When Models Have More Than One Shortcut

A word-for-word script for the 18-slide deck. At a normal speaking pace (about
140 words a minute), the talk runs about 11 minutes. The three QMNIST slides
(7, 8 and 16) add about a minute: if you need to fit 10 minutes, shorten the
related-work slide or skip slide 8 and summarize it in one sentence.

| Speaker | Slides | Content |
|---|---|---|
| 1 | 1–3 | Title, problem, dataset |
| 2 | 4–8 | Our idea, related work, setup, held-out QMNIST test set |
| 3 | 9–11 | Baseline, hard-example pruning, JTT |
| 4 | 12–14 | Shortcut shift, color randomization, weight pruning |
| 5 | 15–18 | Summary, test-set check, limitations and plan, takeaways |

---

## Speaker 1: slides 1–3 (about 2 min)

### Slide 1: Title

> Hi everyone, we're [team names]. Our project is about what happens when a
> model has *more than one* shortcut it can take, and which kinds of fixes
> actually help.

### Slide 2: Problem and motivation

> Here's the problem. A model can reach 99.6% training accuracy without ever
> learning the thing we care about. It just finds an easier feature that
> happens to predict the label, like a background color. That's called a
> *shortcut*.
>
> Most debiasing methods are designed and tested with *one* shortcut in mind.
> But real data often has several at once. And there's a known risk: if you
> fix one shortcut, the model can simply switch to another. Li and colleagues
> called this the "Whac-A-Mole" dilemma.
>
> So our question is: when we select data, reweight it, intervene on the
> inputs, or prune the model, what happens to *each* shortcut separately?

### Slide 3: Dataset

> To study this we use Multi-Color MNIST. Each image is a handwritten digit
> with two background colors, one on the left half and one on the right.
>
> In training, the left color matches the digit 99% of the time and the right
> color 95% of the time. So there are two shortcuts, one stronger than the
> other. At test time, both colors are random.
>
> We split images into four groups. "A" means a color agrees with the digit,
> "C" means it conflicts. As the table shows, training is almost all AA, and
> only 25 images have both colors wrong. At test time it's the opposite: most
> images are CC.
>
> So we focus on *worst-group accuracy*, the accuracy on the hardest of the
> four groups. It tells us whether the model actually reads the digit.

---

## Speaker 2: slides 4–8 (about 3 min)

### Slide 4: Our idea

> Our idea is to test four different approaches on the same two-shortcut
> benchmark, and see what each one does to each shortcut.
>
> First, **data selection**: remove the training images an early model finds
> hardest. Second, **reweighting** with JTT: give the model's early mistakes
> more weight. Third, **intervention**: repaint the left, right, or both
> backgrounds with random colors during training. And fourth, **weight
> pruning**: does robustness survive when we compress the model?
>
> To see *which* shortcut a model uses, we repaint only one side of a test
> image and count how often the prediction changes. If repainting the left
> side changes a lot of predictions, the model is relying on the left color.

### Slide 5: Related work

> Here's the work we build on. DebiAN introduced this dataset. The closest
> paper is "Whac-A-Mole", which showed that fixing one shortcut can make
> another worse. Our project measures that shift directly, shortcut by
> shortcut.
>
> JTT, from Liu and colleagues, upweights an early model's mistakes, but it
> was mostly studied with a single shortcut. Data-pruning work suggests
> keeping hard examples, and we ask whether "hard" is still useful when
> difficulty comes from the shortcut. And pruning research shows compression
> tends to hurt rare groups, so we check whether debiasing survives it.

### Slide 6: Setup

> For a fair comparison, every method uses the same small CNN, the same
> optimizer, five epochs, and three random seeds.
>
> One important detail: we used the dataset's validation split to choose
> settings, like the JTT weight. So it can't also be our test set. Instead we
> built a new held-out test set from 50,000 QMNIST digits. Those are real
> handwritten digits that aren't in MNIST, colored exactly the same way. We
> only used it once, for the final numbers. We also checked that QMNIST's
> slightly different pixels don't change the results: the difference was at
> most 0.02 percentage points.

### Slide 7: Why we needed a new test set

> Here is a problem we found in our own setup. The dataset only comes with a
> training split and a validation split. We used the validation split to
> choose settings, like the pruning ratio and the JTT weight, and then
> reported our results on that same split. Numbers measured on data you tuned
> on can look better than they really are.
>
> Recoloring those same 10,000 digits wouldn't fix it, because the model would
> still be tested on the handwriting we tuned on. So we used QMNIST. It's a
> reconstruction of the original pool MNIST's test set came from, and it
> includes 50,000 handwritten digits that never appeared in MNIST.

### Slide 8: How we built and checked it

> We built the new test set with exactly the same recipe as the original
> dataset. Take a QMNIST digit. Pick a random color label for the left side
> and, separately, for the right side, so the colors tell you nothing about
> the digit. Look up that label's real RGB value in the dataset's own palette,
> and add it to the digit, capped at full brightness.
>
> We checked it four ways. The same recipe rebuilds every validation image
> pixel for pixel. None of the new digits is a copy of an MNIST image.
> QMNIST's pixels are slightly different from MNIST's, but that changes ERM's
> accuracy by at most 0.02 points. And because the set is five times bigger,
> even the smallest group has 503 images, so worst-group accuracy is more
> reliable.

---

## Speaker 3: slides 9–11 (about 2 min)

### Slide 9: Baseline

> Let's start with the baseline, standard training, which we call ERM. It gets
> 99.6% training accuracy. But on test images where both colors are wrong, it
> drops to 16.8%, not much better than guessing among ten digits.
>
> It also shows which shortcut it prefers. When only the left color agrees, it
> gets 97.8% right. When only the right color agrees, just 76.5%. So it leans
> mostly on the stronger, left shortcut.

### Slide 10: Hard-example pruning

> Our first approach was to remove the hardest training examples. It
> backfired.
>
> The reason is in the table. The examples an early model finds hardest are
> exactly the ones where the colors disagree with the digit, the
> counterexamples. Removing just the hardest 10% already deletes almost all
> the CA images and every CC image. At 50%, almost nothing but fully aligned
> images is left.
>
> So worst-group accuracy halves, from 16.8% to 8.5%. That's even worse than
> removing the same number of images at random, which gives 11%.

### Slide 11: JTT

> Our second approach, JTT, uses the same insight in the opposite direction.
> Step one: train a model for one epoch. It mostly learns color. Step two:
> flag the training images it gets wrong, about 600 out of 60,000, and nearly
> all of them have a conflicting color. Step three: train a new model from
> scratch on all the data, with those flagged images counting 50 times in the
> loss.
>
> This works. Worst-group test accuracy goes from 16.8% to 29.6%, and overall
> accuracy from 30% to 40%. The key difference from pruning: we *keep* the
> counterexamples and emphasize them instead of throwing them away.

---

## Speaker 4: slides 12–14 (about 2 min)

### Slide 12: Which shortcut?

> But JTT didn't remove the shortcuts. It moved the model from one to the
> other.
>
> Look at the left table. After JTT, accuracy when the right color agrees goes
> *up*, from 76.5% to 90.7%. Accuracy when the left color agrees goes *down*,
> from 97.8% to 79.6%.
>
> The right table confirms it directly. When we repaint only the left side of
> an image, ERM changes its prediction 67.5% of the time, but JTT only 42.1%.
> When we repaint the right side, it's the other way: ERM 42.8%, JTT 53.3%. So
> JTT reduced reliance on the strong left shortcut, but increased reliance on
> the weaker right one. That's the Whac-A-Mole effect, measured directly.

### Slide 13: Randomization

> Our third approach is to remove a shortcut directly, by giving the
> background random colors during training.
>
> Randomizing only the left color gets 72.9% worst-group accuracy, because the
> model just switches to the right color. Randomizing only the right color gets
> 26.8%, because the stronger left shortcut is still there. Only randomizing
> *both* works: 95.3%. That model barely notices color at all. Repainting
> either side changes only about 1% of predictions.
>
> One caveat: this is an *oracle* method. It only works because we know
> exactly what the shortcuts are and can remove them. In real data that's
> rarely possible, so we treat it as an upper bound. Adding JTT on top didn't
> help, at 92.7%.

### Slide 14: Weight pruning

> Finally, compression. We set the smallest 50% of the model's weights to
> zero, with no retraining, and measured again.
>
> The results barely change, less than half a point for every model. A biased
> model stays biased and a robust model stays robust. So at this level,
> pruning neither fixes nor breaks robustness. We haven't measured actual
> speed-ups, and previous work suggests rare groups suffer first at higher
> sparsity, which we plan to test.

---

## Speaker 5: slides 15–18 (about 2.5 min)

### Slide 15: Summary

> Here's everything on the held-out test set. Orange is worse than the
> baseline, gray is the baseline and the random-pruning control, blue is
> better.
>
> Hard pruning is at the bottom. JTT gives a solid improvement without knowing
> anything about the shortcuts. Randomizing one side helps only partly, and
> randomizing both is near the top.
>
> And importantly, every method scored within 1.6 points of its validation
> result, with the same ranking. So choosing settings on the validation split
> didn't inflate our numbers.

### Slide 16: Results hold on the held-out test set

> Here's the check that our numbers are trustworthy. This table compares each
> method's worst-group accuracy on the validation split and on the new test
> set. Every method is within 1.6 points, and the order of the methods is
> exactly the same. Test scores are slightly lower, which is normal for unseen
> data, but every conclusion holds: hard pruning hurts, JTT helps, and
> randomizing both colors works best.

### Slide 17: Limitations and plan

> There are limitations. We used one small CNN on synthetic data, three seeds,
> and randomization requires knowing the shortcuts.
>
> Before the December 11 report, we plan four experiments. First, vary the
> shortcut strengths. The dataset has versions where both shortcuts are
> equally strong, and we want to see whether JTT still picks a side. Second,
> add baselines that use group labels, like Group DRO and last-layer
> retraining, to fill the gap between JTT and the oracle. Third, randomize
> only part of the training images, which is more realistic. And fourth, test
> pruning at higher sparsity, with fine-tuning, for each group.

### Slide 18: Takeaways

> To wrap up, three takeaways. One: deleting hard examples deletes the
> counterexamples you need. Two: reweighting them helps, but can move the
> model onto the other shortcut. Three: removing one shortcut isn't enough.
> You have to remove both.
>
> Thank you. We're happy to take questions.

---

## Likely TA questions, and short answers

- **"Why is overall accuracy lower than balanced accuracy?"** 81% of test
  images are CC, the hardest group, so overall accuracy is mostly CC accuracy.
- **"Why did JTT help?"** Its upweighted set is almost all conflicting-color
  images, so it counteracts how rare they are in training.
- **"Why is JTT + both worse than both alone?"** We don't know yet. Weighting
  the original mistakes may stop helping once colors are random. It needs a
  controlled test.
- **"Does pruning make it faster?"** We didn't measure that. Zeros in a normal
  dense model don't save time or memory by themselves.
- **"Why not just use the validation split as the test set?"** We used it to
  choose the pruning ratio and the JTT weight, so it was no longer unseen. The
  QMNIST test set was used once, only for the final numbers.
- **"What did *you* do?"** Each person should prepare their own answer, since
  each member is graded on their individual contribution.

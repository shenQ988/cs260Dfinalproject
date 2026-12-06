# Handoff: run UrbanCars on Google Colab

Context for a new Claude session working on this repository (branch `added-QMNIST-test`).

## Project in one paragraph

CS 260D project on models with two spurious shortcuts (Multi-Color MNIST: left color 99% and right color 95%
predictive in training, random at test time). Main findings: hard-example pruning hurts (worst-group 16.8% -> 8.5%),
JTT helps (16.8% -> 29.6%) but shifts reliance from the left color to the right one, and randomizing both colors works
best (95.3%). Results are confirmed on a held-out QMNIST test set (`make_qmnist_test.py`, `evaluate_qmnist_test.py`,
`heldout_analysis.py`), and `equal_strength.py` shows that with equally strong shortcuts JTT reduces reliance on both
instead of shifting. See `README.md` and `presentation_script.md`. The final report is due December 11.

## The task

Run `notebooks/urbancars_colab.ipynb` on Google Colab (free T4 GPU) to test the same question on real photographs
(UrbanCars, Li et al., CVPR 2023): background and a co-occurring object are the two shortcuts. The notebook builds an
UrbanCars subset, then trains ERM, JTT and "both randomized" with the authors' code. It saves every stage to Google
Drive (`MyDrive/urbancars_project/`), so after a disconnect, *Run all* again resumes. Expected time: ~3-4.5 hours.

Steps in the browser:
1. Open https://colab.research.google.com and sign in (the user signs in; never handle their password).
2. File -> Upload notebook -> `notebooks/urbancars_colab.ipynb` from this repository.
3. Runtime -> Change runtime type -> T4 GPU.
4. Colab Secrets (key icon, left sidebar): `KAGGLE_USERNAME` and `KAGGLE_KEY` with notebook access on. The user
   enters these values; the key is private and must not be copied anywhere else.
5. Runtime -> Run all, approve the Google Drive prompt, keep the tab active.
6. If a cell fails, read the error, fix the notebook here (it is generated from the cells shown in the .ipynb), and
   rerun. Known risks: the Kaggle Stanford Cars mirror (`KAGGLE_DATASET` in the first cell) and the Places365 server.
7. When it finishes, copy the results table (also in `MyDrive/urbancars_project/results/urbancars_results.csv`) back
   into this repository under `outputs/urbancars/` and summarize: does JTT shrink one gap (background or object) while
   widening the other, and does "both randomized" remove both?

Changes from the paper to report: Mask R-CNN instead of MaskFormer for car masks, ResNet-18 for 10 epochs instead of
ResNet-50 for 300, and only the needed subsets of Places365 and COCO are downloaded.

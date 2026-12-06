# PUSL3123 AI and Machine Learning: Assessment 1 (Set Exercises)

**CIFAR-10 image classification with PyTorch: MLP vs CNN, regularisation, and the effect of network width and depth.**

![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c)
![Python 3.12](https://img.shields.io/badge/Python-3.12.10-3776ab)
![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76b900)
![Dataset CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-blue)
![Reproducible](https://img.shields.io/badge/clean%20re--run-12%2C859%20%2F%2012%2C859%20values%20identical-brightgreen)

> Group: 88. Members and their contributions are listed in the *Individual Contributions* section of the report.

This repository holds four Jupyter notebooks, one per exercise of the PUSL3123 Assessment 1 brief, together with every saved result, every figure and the tooling used to check that the code and the report agree. All numbers quoted below are read from `results/*.json`, which the notebooks write; none were typed by hand.

---

## Results at a glance

| Exercise | Question | Headline result (CIFAR-10 test accuracy) |
|---|---|---|
| 1 | How well does a three-layer MLP classify CIFAR-10? | **53.25%** (training 90.51%, strong overfitting) |
| 2 | Does a three-layer CNN do better, and why? | **71.29%** with **61× fewer parameters** (60,362 vs 3,676,682) |
| 3 | Do dropout and data augmentation improve generalisation? | Both add about **+4 points** (75.40% and 75.59%, 3 seeds); augmentation reaches **77.95%** at 60 epochs |
| 4 | How do width and depth affect accuracy, cost and overfitting? | **Depth wins**: four blocks reach **74.96%** at 2.7× the MACs; extra width only helps at a lower learning rate |

Key lessons from the project:

1. Convolution's local receptive fields and weight sharing matter more than raw parameter count.
2. A smaller train–test gap is not by itself evidence of better generalisation: augmentation closes most of its gap by *lowering* training accuracy.
3. Training choices (epoch budget, learning rate) can reverse a conclusion, which the two extensions demonstrate.
4. Single-run differences of one or two points are unreliable; three seeds with paired differences changed several conclusions.

---

## Table of contents

1. [Assessment overview](#1-assessment-overview)
2. [Repository structure](#2-repository-structure)
3. [Quick start](#3-quick-start)
4. [Experimental protocol](#4-experimental-protocol)
5. [Engineering decisions](#5-engineering-decisions)
6. [Exercise 1: Multi-layer perceptron](#6-exercise-1-multi-layer-perceptron)
7. [Exercise 2: Convolutional neural network](#7-exercise-2-convolutional-neural-network)
8. [Exercise 3: Regularisation and generalisation](#8-exercise-3-regularisation-and-generalisation)
9. [Exercise 4: Width, depth and complexity](#9-exercise-4-width-depth-and-complexity)
10. [Discussion: is this the highest accuracy possible?](#10-discussion-is-this-the-highest-accuracy-possible)
11. [Figures](#11-figures)
12. [Verification and quality assurance](#12-verification-and-quality-assurance)
13. [Development history](#13-development-history)
14. [Limitations and future work](#14-limitations-and-future-work)
15. [Submission contents](#15-submission-contents)
16. [Use of generative AI and source acknowledgement](#16-use-of-generative-ai-and-source-acknowledgement)
17. [References](#17-references)

---

## 1. Assessment overview

| Item | Detail |
|---|---|
| Module | PUSL3123 AI and Machine Learning (20 credits, 100% coursework) |
| Assessment | Assessment 1, Set Exercises: 50% of the module, group submission |
| Dataset | CIFAR-10 via `torchvision.datasets.CIFAR10`: 50,000 training and 10,000 test images, 32 × 32 RGB, 10 balanced classes |
| Framework | PyTorch |
| Deliverables | A PDF report (3,000 words, all four exercises) and a ZIP of separate notebooks, one per exercise |
| Marking (per exercise) | Report content 60%, report presentation 20%, source code 20% |

The four exercises and their marks:

| # | Exercise | Marks | What the brief asks for | Where it is answered |
|---|---|---|---|---|
| 1 | MLP | 13 | Three trainable layers; suitable activation, loss and optimiser; PyTorch preprocessing, training and evaluation; training and test performance; training and validation loss plots | `Ex1_MLP.ipynb`, report §2 |
| 2 | CNN | 10 | Three trainable layers; same partitions and comparable settings; compare accuracy, training and validation loss, and parameters with the MLP; discuss how convolution affects feature learning | `Ex2_CNN.ipynb`, report §3 |
| 3 | Regularisation | 17 | Dropout and data augmentation (rotation/translation), each independently against the unchanged Ex2 baseline; same partitions; compare training accuracy, test accuracy and their difference in a table or graph; discuss | `Ex3_Regularisation.ipynb`, report §4 |
| 4 | Width and depth | 10 | Three widths and three depths; record validation accuracy, training loss and parameters; graphs; discuss complexity, accuracy, training behaviour and overfitting | `Ex4_Width_Depth.ipynb`, report §5 |

**The test-set rule.** The brief forbids using the CIFAR-10 test partition for training, hyper-parameter tuning or model selection. Every choice in this project (epoch, dropout rate, learning rate in the extension) is made on a validation set held out from the training partition. The test set is only evaluated once training is finished.

---

## 2. Repository structure

```
model-ML/
├── Ex1_MLP.ipynb                  Exercise 1: three-layer MLP
├── Ex2_CNN.ipynb                  Exercise 2: three-layer CNN and comparison with the MLP
├── Ex3_Regularisation.ipynb       Exercise 3: dropout, augmentation, ablation, 60-epoch extension
├── Ex4_Width_Depth.ipynb          Exercise 4: width/depth sweep, complexity, learning-rate extension
├── README.md                      This file
├── requirements.txt               Exact package versions used for the submitted results
├── results/
│   ├── ex1_mlp.json               Exercise 1 metrics, history, confusion matrix
│   ├── ex2_cnn.json               Exercise 2 metrics, history, confusion matrix, comparison
│   ├── ex3_regularisation.json    Exercise 3: all runs, summaries, paired differences, ablation
│   ├── ex3_extension_60_epochs.json
│   ├── ex4_width_depth.json       Exercise 4: all runs, summaries, parameters, MACs, timings
│   ├── ex4_extension_lr.json
│   └── figures/                   25 figures written by the notebooks
├── report_figures/
│   ├── INDEX.md                   Which file is which report figure
│   ├── fig01 … fig11              The 11 report figures, numbered in report order
│   ├── extra/                     11 further figures not used in the report
│   └── make_report_figures.py     Builds report Figures 2, 4, 6 and 9 from results/*.json
└── tools/
    └── compare_results.py         Value-by-value comparison of two results folders (not in the ZIP)
```

Not committed: `data/` (downloaded automatically), `.venv/`, checkpoints and caches (see `.gitignore`).

---

## 3. Quick start

### 3.1 Environment

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used for the submitted results (Python 3.12.10, Windows 11):

| Package | Version |
|---|---|
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 (CUDA 12.1 builds) |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| jupyter / ipykernel / nbconvert / nbformat | 1.1.1 / 7.4.0 / 7.17.2 / 5.11.1 |

**GPU.** An NVIDIA GPU with CUDA is recommended and is used automatically when present. On a CPU-only machine, replace the two torch lines in `requirements.txt` with `torch==2.5.1` and `torchvision==0.20.1` (see the comment at the top of the file). The notebooks print a clear message when they fall back to the CPU; everything still runs, but Exercises 3 and 4 become very slow and results can differ slightly from the GPU run.

**Data.** CIFAR-10 is not included. `torchvision` downloads it into `data/` the first time a notebook runs. If the download fails, the notebook raises a `RuntimeError` explaining how to fix it (check the internet connection, or place the extracted dataset in `data/` manually).

### 3.2 Run order and runtimes

Run the notebooks in this order from the project folder, so that `data/` and `results/` are created there. Exercise 2 reads the Exercise 1 results, and Exercise 4 checks its baseline against the Exercise 3 results; each raises `FileNotFoundError` with a clear message if the earlier notebook has not been run.

| Order | Notebook | Content | Runtime (RTX 4050 Laptop GPU) |
|---|---|---|---|
| 1 | `Ex1_MLP.ipynb` | One MLP, 30 epochs | about 30 s |
| 2 | `Ex2_CNN.ipynb` | One CNN, 30 epochs, comparison and visualisation | about 40 s |
| 3 | `Ex3_Regularisation.ipynb` | 27 main runs + 12 extension runs (60 epochs) | about 25 min |
| 4 | `Ex4_Width_Depth.ipynb` | 21 main runs + 9 extension runs (learning rate 3e-4) | about 35 min |

### 3.3 Running

* **Interactive:** open a notebook in Jupyter or VS Code and choose *Run All*.
* **Headless, outputs saved in the notebook:**

  ```bash
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Ex1_MLP.ipynb
  ```

* **Smoke test:** set `QUICK_RUN=1` (PowerShell: `$env:QUICK_RUN="1"`) for a 2-epoch run that checks everything works. A smoke test overwrites `results/`, so finish with a full run.

Each notebook writes its numbers to `results/` and its figures to `results/figures/`. On the same hardware and package versions the accuracies and losses reproduce exactly; recorded training times vary slightly from run to run.

---

## 4. Experimental protocol

One protocol is shared by every notebook, so that every comparison is controlled.

### 4.1 Data

| Partition | Images | Use |
|---|---|---|
| Training | 45,000 | Gradient updates |
| Validation | 5,000 | Epoch selection, dropout-rate selection, learning-rate comparison |
| Test | 10,000 | Final reporting only |

* The validation set is a seeded random split of the 50,000-image training partition (`SPLIT_SEED = 42`). It is **identical in every experiment and every run**, and two `assert` statements check the sizes and that no image is in both the training and validation sets.
* Images are normalised per channel with the mean and standard deviation of the 50,000-image training partition. (Computing them on 45,000 images instead changes them by at most 0.0001; the test set is never involved.)
* Augmentation is used only in Exercise 3, and only on training batches.

### 4.2 Training

| Setting | Value | Reason |
|---|---|---|
| Loss | Cross-entropy (includes the softmax) | Standard loss for multi-class classification |
| Optimiser | Adam (Kingma and Ba, 2015) | Per-parameter adaptive step sizes; trains reliably with little tuning |
| Learning rate | 1e-3 (3e-4 in the Ex4 extension) | Adam default |
| Batch size | 128 | |
| Epochs | 30 (60 in the Ex3 extension) | |
| Model selection | Weights of the epoch with the **best validation accuracy** are restored | Acts as early stopping without touching the test set |

### 4.3 Repetitions and statistics

* Exercises 1 and 2 are single runs with seed 42.
* Exercises 3 and 4 run every configuration with **three seeds (42, 43, 44)**. The run seed changes weight initialisation, batch order, dropout masks and augmentation, but never the data split.
* Results are **mean ± sample standard deviation** (`ddof=1`). Comparisons between methods use **paired differences by seed**, which removes run-to-run variation shared by both methods.
* Three seeds give only a rough estimate of spread. They also exclude the sampling uncertainty of the test set itself, which is about ±0.4 points for 10,000 images at 75% accuracy.

### 4.4 Metric definitions

| Metric | Definition |
|---|---|
| Training accuracy | Measured on the **clean** training images in evaluation mode, so dropout and augmentation do not distort it |
| Running training accuracy/loss | Averaged over the training batches during an epoch (with dropout and augmentation active) |
| Gap (Ex1–Ex3) | Training accuracy − test accuracy, in percentage points |
| Gap (Ex4) | Training accuracy − validation accuracy, in percentage points |
| Parameters | Trainable parameters (`requires_grad=True`) |
| MACs | Multiply–accumulate operations per image, counted with forward hooks on every convolution and linear layer |
| s/epoch | Training seconds per epoch on one GPU; indicative only |

---

## 5. Engineering decisions

### 5.1 GPU-resident data pipeline

The first Exercise 1 implementation used a standard `DataLoader` and took about **470 s** for 30 epochs, almost all of it spent on the CPU feeding the GPU. The final notebooks use a small `GPULoader` class instead:

* each partition is held on the GPU as one `uint8` tensor (about 185 MB for all 60,000 images);
* each batch is shuffled, converted to float and normalised on the GPU;
* an optional `augment` callable is applied per batch on the GPU.

The same 30-epoch MLP run now takes about **17 s**, roughly **26× faster**, which is what made three seeds per configuration and both extensions affordable.

### 5.2 GPU data augmentation

Flip, translation and rotation are implemented together as one random affine transform per image using `torch.nn.functional.affine_grid` and `grid_sample`:

* horizontal flip with probability 0.5;
* translation by up to ±4 pixels in each direction;
* rotation by up to ±10°;
* exposed borders filled with zeros on the normalised images, which is the dataset mean colour, so no black corners appear.

Each transform can be switched on separately, which is what the ablation in Exercise 3 uses.

### 5.3 Parametrised CNN

Exercise 4 builds every network from one function, `make_cnn(channels)`. Each entry in `channels` adds one block (3 × 3 convolution with padding 1, ReLU, 2 × 2 max-pooling), followed by one linear classifier. `make_cnn([32, 64])` is exactly the Exercise 2 CNN, and the Exercise 4 baseline reproduces the Exercise 3 baseline exactly for every seed.

### 5.4 Robustness

* Clear errors instead of crashes: failed dataset download (`RuntimeError`), missing earlier results (`FileNotFoundError`), split-size and split-overlap checks (`assert`).
* A visible message when the GPU is not available.
* Every reported number is saved to JSON (configuration, device, per-epoch history, final metrics, summaries, paired differences, confusion matrices), so tables and figures are always produced from saved data, never re-typed.

### 5.5 Reproducibility

* Fixed split seed and run seeds; seeds are set for Python, NumPy and PyTorch (CPU and CUDA), with `cudnn.deterministic = True` and `cudnn.benchmark = False`; the batch order comes from a seeded generator.
* A clean re-run of all four notebooks reproduced **all 12,859 saved values identically** (see §12).

---

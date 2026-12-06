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
## 6. Exercise 1: Multi-layer perceptron

### Architecture

```
Input 3×32×32 → Flatten (3,072)
→ Linear(3,072 → 1,024) → ReLU
→ Linear(1,024 → 512)   → ReLU
→ Linear(512 → 10)      → logits (softmax inside the cross-entropy loss)
```

* **3,676,682** trainable parameters, 3.15 million of them in the first layer.
* ReLU avoids the vanishing gradients of saturating activations; no regularisation is used, so this is a plain baseline.

### Results (seed 42, selected epoch 26)

| Partition | Loss | Accuracy |
|---|---|---|
| Training (clean) | 0.277 | 90.51% |
| Validation | 3.033 | 53.84% |
| Test | 2.970 | **53.25%** |

### Analysis

* **Strong overfitting:** a 37.3-point gap between training and test accuracy.
* **Loss vs accuracy:** validation loss is lowest at epoch 5 (1.37) and climbs to 3.12 by epoch 30, while validation accuracy stays at about 51–54%. The network becomes more *confident* in wrong predictions rather than less *accurate*, which is why epochs are selected on validation accuracy.
* **Errors:** per-class test accuracy ranges from 66.2% (aeroplane) to 34.4% (cat). The largest confusions are between similar classes: cat→dog (209 images), dog→cat (194), truck→automobile (166) and bird→deer (159).
* **Why:** an MLP treats every pixel as an independent input with no notion of neighbourhood or shape, so it can only learn global colour and layout templates. Classes with distinctive backgrounds (aeroplane: sky) score best.

---

## 7. Exercise 2: Convolutional neural network

### Architecture (three trainable layers)

```
Input 3×32×32
→ Conv2d(3 → 32, 3×3, padding 1)  → ReLU → MaxPool 2×2   (32×16×16)
→ Conv2d(32 → 64, 3×3, padding 1) → ReLU → MaxPool 2×2   (64×8×8)
→ Flatten (4,096) → Linear(4,096 → 10)
```

Same data partitions and training settings as Exercise 1.

### MLP vs CNN (single runs, seed 42)

| Metric | MLP | CNN |
|---|---|---|
| Training accuracy | 90.51% | 87.19% |
| Validation accuracy | 53.84% | 72.38% |
| **Test accuracy** | 53.25% | **71.29%** |
| Train–test gap (points) | 37.3 | 15.9 |
| Training loss (selected model) | 0.277 | 0.384 |
| Validation loss (selected model) | 3.033 | 0.910 |
| Selected epoch | 26 | 13 |
| **Trainable parameters** | 3,676,682 | **60,362** |
| MACs per image | 3.7 M | 5.6 M |
| Training time, 30 epochs | 17.2 s | 26.6 s |

### Analysis

* The CNN gains **+18.0 test points with 61× fewer parameters** and less than half the overfitting gap.
* Its validation loss bottoms out at 0.84 (epoch 8) against 1.37 for the MLP, but still rises to 1.54 by epoch 30, so early stopping remains necessary.
* It trains *slower* despite being smaller, because each kernel is applied at every position: about 5.6 million MACs per image against 3.7 million (3,072·1,024 + 1,024·512 + 512·10 = 3,675,136) for the MLP.

**Why convolution helps** (LeCun et al., 1998):

1. **Local receptive fields:** each unit learns local patterns such as edges and colour transitions.
2. **Weight sharing:** one kernel is reused everywhere, so the first layer needs only 896 parameters against 3.15 million in the MLP, and a pattern learned in one place is detected anywhere (translation equivariance).
3. **Pooling and depth:** pooling adds tolerance to small shifts, and the second layer combines first-layer features into larger patterns. The feature-map figure shows edge and colour detectors in layer 1 and coarser, sparser maps in layer 2.

Every class improves, most for deer (+25.5 points) and automobile (+25.3) and least for bird (+7.8). Cat (51.8%) and bird (49.9%) remain the hardest classes, and dog→cat (178 images) is still the largest confusion.

---

## 8. Exercise 3: Regularisation and generalisation

### Method

* **Baseline:** the unchanged Exercise 2 CNN.
* **Dropout** (Srivastava et al., 2014) on the 4,096 flattened features before the final linear layer, which holds 68% of the parameters. The rate was chosen on **validation** accuracy (three seeds):

  | Dropout rate | 0.25 | **0.5** | 0.75 |
  |---|---|---|---|
  | Validation accuracy | 75.27% | **76.32%** | 75.79% |

* **Data augmentation** (Shorten and Khoshgoftaar, 2019) on training batches only: horizontal flip, ±4 px translation and ±10° rotation.
* Each technique is compared **independently** with the baseline. A **combined** model (dropout 0.5 plus augmentation) is added as an extra.
* 3 seeds × (baseline + 3 dropout rates + 4 augmentation variants + combined) = **27 runs**.

### Main results (30 epochs, mean ± sd over 3 seeds; all models 60,362 parameters)

| Method | Training % | Validation % | **Test %** | Gap (train − test) | Test change vs baseline (paired) | Selected epoch |
|---|---|---|---|---|---|---|
| Baseline | 85.87 ± 1.15 | 72.43 ± 0.05 | 71.24 ± 0.06 | 14.63 ± 1.10 | n/a | 12.0 |
| Dropout (p = 0.5) | 85.65 ± 0.56 | 76.32 ± 0.18 | 75.40 ± 0.30 | 10.25 ± 0.48 | +4.16 ± 0.24 | 27.0 |
| Augmentation | 77.60 ± 0.51 | 76.45 ± 0.71 | **75.59 ± 0.68** | 2.01 ± 0.33 | **+4.34 ± 0.65** | 28.7 |
| Combined | 75.06 ± 0.53 | 74.51 ± 0.57 | 73.67 ± 0.80 | 1.39 ± 0.27 | +2.43 ± 0.74 | 29.3 |

* Both techniques add about four test points and **cannot be ranked at 30 epochs** (augmentation − dropout = +0.18 ± 0.69).
* They close the gap differently. Dropout keeps training accuracy (85.87% → 85.65%) and **raises test accuracy**. Augmentation lowers training accuracy by 8.3 points, so about two thirds of its 12.6-point gap reduction comes from a **lower training score**. A smaller gap alone is therefore not proof of better generalisation.
* Baseline validation loss turns upwards after about epoch 8; the regularised models keep improving or level off.

### Augmentation ablation

| Transform | Validation % | Test % | Test change vs baseline |
|---|---|---|---|
| Flip only | 75.42 ± 0.51 | 74.12 ± 0.74 | +2.88 ± 0.68 |
| **Translation only** | **77.15 ± 0.30** | **76.28 ± 0.42** | **+5.03 ± 0.43** |
| Rotation only | 74.15 ± 0.61 | 72.95 ± 0.26 | +1.71 ± 0.19 |
| All three | 76.45 ± 0.71 | 75.59 ± 0.68 | +4.34 ± 0.65 |

Translation alone beats all three together by 0.69 ± 0.45 points: CIFAR-10 objects vary in position and left–right orientation but are usually upright, and rotation adds interpolation blur and empty corners. The three-transform variant remains the main method because it was fixed before the results were seen.

### Combined model

At 30 epochs the combined model beats the baseline but is **worse than either technique alone** (−1.92 ± 0.57 vs augmentation, −1.73 ± 0.58 vs dropout). Its training accuracy falls to 75.1%, which suggests this small network is over-regularised or under-trained with both.

### Extension: 60 epochs (outside the main protocol)

The regularised runs selected epochs 27–29 of 30, so the 30-epoch budget may have favoured the baseline. All four methods were repeated for 60 epochs (12 runs):

| Method | Training % | Validation % | **Test %** | Gap | Selected epoch |
|---|---|---|---|---|---|
| Baseline | 85.87 ± 1.15 | 72.43 ± 0.05 | 71.24 ± 0.06 | 14.63 ± 1.10 | 12.0 ± 1.0 |
| Dropout (p = 0.5) | 88.78 ± 1.19 | 77.29 ± 0.36 | 76.37 ± 0.81 | 12.40 ± 0.64 | 46.3 ± 7.4 |
| **Augmentation** | 80.37 ± 0.27 | **78.38 ± 0.58** | **77.95 ± 0.16** | 2.42 ± 0.25 | 54.3 ± 5.1 |
| Combined | 77.84 ± 0.29 | 77.23 ± 0.59 | 76.02 ± 0.33 | 1.81 ± 0.04 | 55.3 ± 3.1 |

With more training, **augmentation pulls ahead** (+1.09 ± 0.56 validation points over dropout, about +1.6 test points). The combined model catches up with dropout (−0.05 ± 0.47) but stays below augmentation alone (−1.93 ± 0.22 test). Augmentation and the combined model still peaked at epochs 54–55, so they may not have fully converged.

### Takeaways

* Dropout regularises the classifier: with most parameters in the final layer, randomly silencing half its inputs stops units co-adapting.
* Augmentation enlarges the effective training set with label-preserving shifts and flips; its advantage grows with training time because augmented data is harder to fit.
* Rotation is the least useful transform, and combining the two techniques brought no benefit over augmentation alone within these budgets.

---

## 9. Exercise 4: Width, depth and complexity

### Design

* **Width** at fixed depth (two blocks): 16-32, **32-64 (baseline)**, 64-128, 128-256 channels.
* **Depth** with doubling channels: 32 (one block), **32-64 (baseline)**, 32-64-128, 32-64-128-256.
* Everything else fixed (kernel, pooling, optimiser, 30 epochs, no dropout or augmentation); three seeds; **21 runs**.

### Results (learning rate 1e-3, mean ± sd over 3 seeds)

| Channels per block | Parameters | MACs (M) | s/epoch | **Validation %** | Test % | Gap (train − val) | Training loss |
|---|---|---|---|---|---|---|---|
| 16-32 | 25,578 | 1.64 | 0.54 | 69.96 ± 0.20 | 68.52 ± 0.16 | 8.69 ± 2.40 | 0.625 |
| **32-64 (baseline)** | 60,362 | 5.64 | 0.93 | 72.43 ± 0.05 | 71.24 ± 0.06 | 13.45 ± 1.18 | 0.422 |
| 64-128 | 157,578 | 20.73 | 2.56 | 73.51 ± 0.96 | 72.19 ± 0.33 | 16.62 ± 2.52 | 0.304 |
| 128-256 | 462,602 | 79.20 | 6.15 | 72.47 ± 0.21 | 72.21 ± 0.42 | 12.37 ± 2.07 | 0.447 |
| 32 (one block) | 82,826 | 0.97 | 0.64 | 66.35 ± 0.50 | 65.19 ± 0.51 | 11.35 ± 1.29 | 0.664 |
| 32-64-128 | 113,738 | 10.34 | 1.19 | 75.59 ± 0.61 | 74.75 ± 0.57 | 14.46 ± 3.16 | 0.306 |
| **32-64-128-256** | 398,666 | 15.05 | 1.44 | **76.11 ± 0.26** | **74.96 ± 0.35** | 18.22 ± 5.43 | 0.176 |

### Depth vs width (paired validation differences vs baseline)

| Change | Δ validation accuracy |
|---|---|
| One block instead of two | −6.08 ± 0.49 |
| Third block | +3.17 ± 0.58 |
| Fourth block (vs baseline) | +3.69 ± 0.24 (the 4th block itself adds +0.52 ± 0.35, within noise) |
| Width 16-32 | −2.47 ± 0.25 |
| Width 64-128 | +1.08 ± 0.94 (not clearly different from zero) |
| Width 128-256 | +0.04 ± 0.26, for **14× the MACs and 6.6× the time per epoch** |

### Complexity

* **Parameter count is a poor guide to cost.** The widest two-block network (462,602 parameters) and the four-block network (398,666) are similar in size, yet the wide one needs 5.3× the MACs and 4.3× the time per epoch and is 3.6 points worse.
* Pooling halves the resolution after every block, so deeper layers run on small maps and are cheap; widening multiplies the cost of the high-resolution layers.
* In the one-block network **98.9% of parameters sit in the final linear layer**: it has more parameters than the baseline but is far weaker, because fully connected parameters do not replace convolutional feature extraction.
* The four-block network beats 64-128 by 2.61 ± 0.70 points with **fewer** MACs (15.05 M vs 20.73 M).

### Overfitting

Every network overfits at this learning rate without regularisation. Mean validation loss reaches its minimum between epochs 4 and 14 and then rises; for the four-block network it is lowest at epoch 5 (0.73) and reaches 1.94 by epoch 30, even though its accuracy is the best, so selecting by accuracy hides growing over-confidence. The gap grows with capacity (18.2 ± 5.4 points for the deepest model); the smallest network has the lowest gap but also the lowest accuracy.

### Extension: learning rate for wider models (outside the main protocol)

The 128-256 network ended with a training loss as high as the baseline's (0.20 vs 0.19 at epoch 30) despite 7.7× the parameters, which pointed to an optimisation problem rather than a capacity limit. The three widths were retrained at **learning rate 3e-4** (9 runs), compared on validation accuracy:

| Channels | Learning rate | **Validation %** | Test % | Selected epoch | Training loss at epoch 30 |
|---|---|---|---|---|---|
| 32-64 | 1e-3 | 72.43 ± 0.05 | 71.24 ± 0.06 | 12.0 ± 1.0 | 0.192 |
| 32-64 | 3e-4 | 71.71 ± 0.53 | 70.91 ± 0.35 | 23.0 ± 6.0 | 0.498 |
| 64-128 | 1e-3 | 73.51 ± 0.96 | 72.19 ± 0.33 | 10.3 ± 2.1 | 0.067 |
| 64-128 | 3e-4 | 74.07 ± 0.25 | 73.09 ± 0.21 | 16.0 ± 1.7 | 0.167 |
| 128-256 | 1e-3 | 72.47 ± 0.21 | 72.21 ± 0.42 | 11.0 ± 2.0 | 0.203 |
| **128-256** | **3e-4** | **74.73 ± 0.27** | **73.26 ± 0.48** | 12.3 ± 5.9 | 0.030 |

At 3e-4 the widest model is **+2.30 ± 0.28 points above the baseline at the baseline's own better rate** and +0.65 ± 0.34 above 64-128. Width therefore *does* help, but only with a smaller step size and at a large compute cost: the "no width gain" result at 1e-3 was partly an artefact of a single learning rate.

### Takeaways

* Stacking small convolutional blocks with pooling, as in VGG (Simonyan and Zisserman, 2015), was the most efficient way to add capacity: two extra blocks cost 2.7× the MACs and about 1.5× the time for +3.7 points.
* Larger models overfit more, so regularisation (Exercise 3) matters more as networks grow.

---

## 10. Discussion: is this the highest accuracy possible?

No, and it does not need to be. The brief fixes the architectures (three trainable layers in Exercises 1 and 2, with Exercise 3 built on the Exercise 2 baseline) and marks the quality of controlled comparisons, not the top score.

| Model family | Typical CIFAR-10 test accuracy (approximate) | This project |
|---|---|---|
| Three-layer MLP | 50–56% | 53.25% |
| Three-layer CNN, no regularisation | 68–73% | 71.29% |
| Small CNN with augmentation | 75–80% | 77.95% (60 epochs) |
| Deeper CNN + batch norm + augmentation + LR schedule | 85–90% | not in scope |
| ResNet-style networks | 93–96% | not in scope |
| Large pretrained models | about 99% | not in scope |

Pushing accuracy higher would have meant changing the baseline, which would break the controlled comparisons the exercises require. The future-work section lists the changes that would.

---

## 11. Figures

The 11 report figures are in `report_figures/`, numbered as in the report:

| Report figure | File | Shows |
|---|---|---|
| 1 | `fig01_ex1_mlp_training_validation_curves.png` | MLP training and validation loss and accuracy per epoch |
| 2 | `fig02_ex2_mlp_vs_cnn_train_val_curves.png` | MLP vs CNN, training **and** validation loss and accuracy |
| 3 | `fig03_ex2_cnn_feature_maps.png` | CNN feature maps of one test image after each convolution |
| 4 | `fig04_ex1_ex2_confusion_matrices.png` | Row-normalised test confusion matrices, MLP vs CNN |
| 5 | `fig05_ex3_augmentation_examples.png` | Original, flip, translation, rotation and combined examples |
| 6 | `fig06_ex3_train_test_gap.png` | Training vs test accuracy and their gap, 30 and 60 epochs |
| 7 | `fig07_ex3_validation_loss.png` | Validation loss of the four Ex3 models (mean ± sd) |
| 8 | `fig08_ex3_ext_60_epoch_validation_loss.png` | Validation loss over 60 epochs |
| 9 | `fig09_ex4_width_depth_summary.png` | Validation accuracy, training loss and parameters vs width and depth |
| 10 | `fig10_ex4_accuracy_vs_parameters.png` | Validation accuracy vs parameters, all seven configurations |
| 11 | `fig11_ex4_ext_learning_rate.png` | Validation accuracy vs width at learning rates 1e-3 and 3e-4 |

Figures 2, 4, 6 and 9 are built from `results/*.json` by:

```bash
python report_figures/make_report_figures.py results <output_folder>
```

`report_figures/extra/` holds 11 more figures (dataset samples, class distribution, first-layer filters, per-class comparison, ablation bars, dropout-rate selection, complexity bars, overfitting gap, validation curves, training loss, per-method accuracy curves). `results/figures/` holds all 25 figures written by the notebooks.

---
## 12. Verification and quality assurance

| Check | Result |
|---|---|
| Clean re-run of all four notebooks from fresh kernels | All cells executed, **no errors** |
| `tools/compare_results.py`, new run vs backup, every value except timings | **12,859 compared, 12,859 identical, 0 different** |
| Every number in the report checked against the JSON | 277 pass; the only mismatches were timings, which were updated to the final run |
| Code checked against what the report claims (split, settings, models, dropout placement, augmentation, seeds, MAC counting, gap definitions) | Matches |
| Ex4 baseline vs Ex3 baseline, per seed | Identical |
| Error paths (download failure, missing earlier results) | Tested separately; each raises a clear error |
| 2-epoch smoke tests (`QUICK_RUN=1`), all four notebooks | Pass |
| Submission ZIP | Valid notebooks (`nbformat.read`), no absolute paths or usernames, no `data/` or `.venv/` |

To repeat the comparison after a re-run:

```bash
python tools/compare_results.py --new results --old ../results_backup_before_final_run
```

Only training-time fields may differ between runs.

---

## 13. Development history

| Stage | Commit | What happened |
|---|---|---|
| Setup | `5dc746b` | Project files, environment and runner instructions |
| Exercise 1 | `e0cc7aa`, `45f21ed` | First MLP notebook, executed run and figures |
| Speed-up | `456fcaa` | DataLoader replaced by the GPU-resident pipeline: 470 s → about 18 s for 30 epochs |
| Exercise 2 | `afd2206` | CNN notebook and MLP comparison |
| Reproducibility | `f49bcc8` | Fixed split seed added to the shared cells; Ex1 and Ex2 re-run |
| Exercise 3 | `e6353a4` | Dropout-rate selection, augmentation ablation, combined model, 3 seeds |
| Exercise 4 | `f27c3c7` | Width/depth sweep with parameters, MACs and timings, 3 seeds |
| Housekeeping | `4856bc8` | `.gitattributes` to keep notebooks on LF line endings |
| Extension 1 | `98fecb2` | Ex3 60-epoch extension: tests whether the 30-epoch budget biased the comparison |
| Extension 2 | `b2f31c7` | Ex4 learning-rate extension: tests whether width failed for optimisation reasons |
| Verification | `937410f` | Clean re-run of everything; 12,859 values identical; report checked line by line |
| Polish | `99fe8f6` | Docstrings, clearer notebook text, normalisation and timing notes |
| Robustness | `35c0e1a` | Source acknowledgement, error handling, split checks, report figures |
| Final | `57b9596`, `9c67373` | Figure sync and README updates |

---

## 14. Limitations and future work

**Limitations**

* Three seeds per configuration give only a rough estimate of variability.
* One dataset, one optimiser (Adam) and mostly one learning rate.
* The dropout rate was chosen on the validation set, so its validation accuracy is slightly optimistic (the test set was never used for selection).
* Each extension varies one factor at a time; depth was only tested at learning rate 1e-3.
* Timings come from one laptop GPU and are indicative only.

**Future work**

* Combine depth with a tuned learning rate and the best augmentation (translation-only or flip + translation).
* Add batch normalisation and a learning-rate schedule (cosine or one-cycle).
* Test deeper residual networks and stronger augmentation (random crops, cutout, mixup).
* Use five or more seeds and confidence intervals.

---

## 15. Submission contents

The submission ZIP contains:

* `Ex1_MLP.ipynb`, `Ex2_CNN.ipynb`, `Ex3_Regularisation.ipynb`, `Ex4_Width_Depth.ipynb`, with all outputs saved;
* `README.md` and `requirements.txt`;
* `results/` (6 JSON files and 25 figures);
* `report_figures/` (11 report figures, 11 extra figures, `INDEX.md`, `make_report_figures.py`).

Excluded: `data/` (downloaded automatically), `.venv/`, `.git/`, `tools/` and caches.

The report is submitted separately as a PDF: four exercises in order, Individual Contributions at the start, conclusion and references at the end, the signed Generative AI declaration as an appendix, 2,942 words within the 3,000-word limit.

---

## 16. Use of generative AI and source acknowledgement

This work was developed with assistance from a generative AI tool (Claude, Anthropic), declared in Appendix A of the report and on the signed university declaration form. AI assistance was used for idea generation, planning, language refinement, solution design, coding assistance, review of code and analysis, and suggestions for tables and figures. All experiments were run on the author's own computer, every reported number comes from the saved results of those runs, and the author checked, ran and can explain all submitted code and text. The same acknowledgement appears at the top of each notebook.

Third-party software: PyTorch and torchvision (Paszke et al., 2019), NumPy and Matplotlib. Dataset: CIFAR-10 (Krizhevsky, 2009).

---

## 17. References

Kingma, D.P. and Ba, J. (2015) 'Adam: a method for stochastic optimization', *3rd International Conference on Learning Representations (ICLR)*, San Diego. Available at: https://arxiv.org/abs/1412.6980.

Krizhevsky, A. (2009) *Learning multiple layers of features from tiny images*. Technical report, University of Toronto. Available at: https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf.

LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based learning applied to document recognition', *Proceedings of the IEEE*, 86(11), pp. 2278–2324. doi:10.1109/5.726791.

Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, pp. 8024–8035.

Shorten, C. and Khoshgoftaar, T.M. (2019) 'A survey on image data augmentation for deep learning', *Journal of Big Data*, 6, article 60. doi:10.1186/s40537-019-0197-0.

Simonyan, K. and Zisserman, A. (2015) 'Very deep convolutional networks for large-scale image recognition', *3rd International Conference on Learning Representations (ICLR)*, San Diego. Available at: https://arxiv.org/abs/1409.1556.

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: a simple way to prevent neural networks from overfitting', *Journal of Machine Learning Research*, 15, pp. 1929–1958. Available at: https://jmlr.org/papers/v15/srivastava14a.html.

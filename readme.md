# Multi-Class Skin Lesion Classification Benchmark (HAM10000)

Comparative evaluation of classical machine learning algorithms against deep convolutional neural networks for automated skin lesion diagnosis across seven diagnostic categories.

---

## 1. Project Overview

This repository benchmarks classical estimators against deep learning architectures using the HAM10000 dataset. The workflow is divided into three functional modules: Module A (data preprocessing and feature engineering), Module B (classical baseline models), and Module C (deep learning models).

### Dataset Summary

| Attribute | Details |
|---|---|
| Dataset | HAM10000 (Human Against Machine with 10000 training images) |
| Source | Harvard Dataverse (https://doi.org/10.7910/DVN/DBW86T) |
| License | CC BY-NC 4.0 |
| Total Images | 10015 dermatoscopic images (600x450 RGB) |
| Unique Lesions | 7470 unique lesions |
| Diagnostic Classes | 7 classes: akiec, bcc, bkl, df, mel, nv, vasc |
| Class Imbalance | 58 to 1 ratio (nv: 6705 vs df: 115) |
| Partitioning Rule | Grouped strictly on `lesion_id` to eliminate cross-split patient leakage |
| Primary Metric | Balanced Multiclass Accuracy (macro recall / mean per-class sensitivity) |

---

## 2. Repository Layout

```
.
|-- config.py                 # Shared constants, paths, class order, and seeds
|-- data.py                   # Metadata parsing, split verification, and class weights
|-- preprocess.py             # Feature extraction, PCA caching, and PyTorch streaming
|-- baselines.py              # Classical ML estimators (Module B)
|-- model.py                  # Custom CNN architecture (Module C)
|-- pretrained.py             # Pretrained EfficientNetB0 transfer pipeline (Module C)
|-- metrics.py                # Unified evaluation metric computation
|-- results.csv               # Central benchmark experiment log
|-- requirements.txt          # Dependency version ranges (minimum versions, not exact pins)
|-- data/
|   `-- HAM10000_metadata.csv # Dataset metadata (images are downloaded separately, see section 3)
|-- splits/
|   `-- splits.csv            # Frozen 70/15/15 lesion-grouped split manifest
|-- models/
|   `-- deep/                 # Best checkpoints (.pt). Only some ship with the repo, see section 4, Module C
|-- results/
|   `-- predictions/          # Deep model (y_true, y_pred) arrays per checkpoint and split (.npz, git-ignored)
|-- figures/
|   |-- data/                 # Module A exploratory figures
|   |-- pipelines/            # Classical and deep pipeline diagrams
|   |-- classical/
|   |   `-- confusion_matrices/
|   |       |-- val/          # Module B default and tuned confusion matrices (validation split)
|   |       `-- test/         # Module B tuned confusion matrices (test split)
|   |-- deep/
|   |   |-- confusion_matrices/   # Module C confusion matrices per model and split
|   |   `-- training_curves/      # Module C loss and balanced accuracy curves
|   |-- benchmarks/           # Cross-model benchmark table and balanced accuracy chart
|   `-- roadmap/              # Future work roadmap
`-- docs/
    |-- Module A development roadmap.md   # Architectural specifications for Module A
    |-- Module B development roadmap.md   # Baseline modeling specs and tuning guide
    |-- Module C development roadmap.md   # Deep learning and transfer learning guide
    |-- Project Proposal.md               # Project proposal and experimental scope
    |-- Project Proposal.pdf              # Submitted proposal
    `-- project_management.md             # Writing map, checkpoints, and deliverables
```

Figure paths are defined once in [config.py](config.py) (`DATA_FIGURES_DIR`, `CLASSICAL_CM_DIR`, `DEEP_CM_DIR`, `DEEP_CURVES_DIR`, `PREDICTIONS_DIR`), and every module writes to those folders.

---

## 3. Environment and Setup

### Installation

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Ingestion

1. Download `HAM10000_images_part_1.zip` and `HAM10000_images_part_2.zip` from Harvard Dataverse.
2. Place archives in `data/` or extract all 10015 images into `data/images/`.
3. Verify that all 10015 images exist and are non-empty (archives in `data/` are extracted automatically if needed):

```bash
python data.py --verify
```

---

## 4. Module Execution and API Reference

### Module A: Preprocessing and Data Pipeline

Provides leak-free data cleaning, visual deliverables, on-disk PCA feature caching for classical models, and a streaming PyTorch DataLoader pipeline for deep architectures.

#### CLI Commands

```bash
# Generate exploratory visual deliverables in figures/data/
python preprocess.py --figures

# Extract and cache 64-component PCA feature matrices in data/
python preprocess.py --features

# Execute geometric resize strategy benchmark
python preprocess.py --benchmark
```

#### Module B Consumer Interface (Classical Models)

Function [`get_classical_data`](preprocess.py) provides 64-component PCA features derived from 64x64 grayscale images. The PCA transformer is fitted strictly on the training partition and cached to `models/baselines/pca_64.joblib` to prevent data leakage. Extracted feature matrices are saved to `data/classical_features_{split_name}.npz`.

```python
from preprocess import get_classical_data

# Loads (N, 64) float32 PCA features and (N,) string targets
X_train, y_train = get_classical_data(split_name="train")
X_val, y_val = get_classical_data(split_name="val")
```

#### Module C Consumer Interface (Deep Models)

Function [`get_deep_loader`](preprocess.py) wraps [`HAM10000Dataset`](preprocess.py) to stream 224x224 RGB images on the fly, avoiding high RAM usage. Augmentations (rotations, flips, affine scaling) are applied strictly to the training split.

```python
from preprocess import get_deep_loader

# Returns PyTorch DataLoader yielding (images, labels)
# images: torch.float32 of shape (B, 3, 224, 224), normalized via ImageNet parameters
# labels: torch.long of shape (B,) with integer targets [0, 6]
train_loader = get_deep_loader(split_name="train", batch_size=32, shuffle=True)
val_loader = get_deep_loader(split_name="val", batch_size=32, shuffle=False)
```

Detailed architectural decisions, label formatting rationale, and augmentation controls are documented in [docs/Module A development roadmap.md](docs/Module%20A%20development%20roadmap.md).

---

### Module B: Classical Baselines

Entry point: [baselines.py](baselines.py)

Models evaluated:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machines (SVM)
- Random Forest

#### CLI Commands

```bash
# Execute untuned baseline evaluation for all 4 models on validation split
python baselines.py --model all

# Execute 5-fold cross-validation grid search and evaluate tuned models on validation split
python baselines.py --model all --tune

# Train and tune a specific model architecture (lr, knn, svm, or rf)
python baselines.py --model rf --tune

# Evaluate selected tuned models on the test split
python baselines.py --model all --tune --eval-test
```

Each run exports one confusion matrix per model and configuration:

| Run | Output |
|---|---|
| Default, validation | `figures/classical/confusion_matrices/val/cm_{model}_default.png` |
| Tuned, validation | `figures/classical/confusion_matrices/val/cm_{model}_tuned.png` |
| Tuned, test | `figures/classical/confusion_matrices/test/cm_{model}_test_tuned.png` |

All estimators consume features via [`get_classical_data`](preprocess.py) and log runs to [results.csv](results.csv) using [`compute_metrics`](metrics.py).

Detailed baseline modeling instructions and tuning protocols are documented in [docs/Module B development roadmap.md](docs/Module%20B%20development%20roadmap.md).

---

### Module C: Deep Learning

Entry points: [model.py](model.py) and [pretrained.py](pretrained.py)

Architectures evaluated:
- Custom Convolutional Neural Network
- Transfer learning with pretrained EfficientNetB0 (feature extraction vs fine-tuning)

Models consume streaming batches via [`get_deep_loader`](preprocess.py) and apply class-weighted loss via [`get_class_weights(as_tensor=True)`](data.py).

#### CLI Commands

```bash
# Train Custom CNN baseline from scratch (35 epochs)
python model.py --epochs 35 --lr 0.001 --batch-size 32

# Evaluate Custom CNN on validation or test split and export confusion matrices
python model.py --eval-split val
python model.py --eval-split test

# Train EfficientNetB0 feature extraction (frozen backbone, 10 epochs)
python pretrained.py --freeze-backbone --epochs 10

# Train EfficientNetB0 full fine-tuning (unfrozen backbone, 10 epochs)
python pretrained.py --epochs 10 --lr 0.0001

# Evaluate EfficientNetB0 checkpoints on validation or test split
python pretrained.py --freeze-backbone --eval-split val
python pretrained.py --freeze-backbone --eval-split test
python pretrained.py --eval-split val
python pretrained.py --eval-split test
```

Training and evaluation outputs:

| Output | Path |
|---|---|
| Training curves | `figures/deep/training_curves/training_curves_{custom_cnn_cosine, efficientnet_b0_frozen, efficientnet_b0_unfrozen}.png` |
| Confusion matrices | `figures/deep/confusion_matrices/cm_{custom_cnn, efficientnet_b0_frozen, efficientnet_b0_unfrozen}_{val, test}.png` |
| Prediction arrays | `results/predictions/{model}_{config}_{split}_preds.npz` |
| Best checkpoints | `models/deep/{model}_{config}_best.pt` |

#### Checkpoints Included in the Repository

Evaluation commands load a saved checkpoint from `models/deep/`. Only some checkpoints are committed:

| Model | Checkpoint file | In repository | Evaluate after cloning |
|---|---|---|---|
| Custom CNN (reported) | `Custom_CNN_adamw_lr0.001_BatchSize32_ep35_cosine1cycle_best.pt` | Yes | `python model.py --eval-split {val,test}` works directly |
| Custom CNN (historical AdamW stage) | `Custom_CNN_adamw_lr0.001_BatchSize32_ep35_best.pt` | Yes | Not used by any current command |
| EfficientNetB0 unfrozen | `efficientnet_b0_backbone_unfrozed_lr0.0001_batchSize32_best.pt` (legacy spelling) | Yes | `python pretrained.py --eval-split {val,test}` works directly. The code falls back to the legacy `unfrozed` spelling when the `unfrozen` file is absent. |
| EfficientNetB0 frozen | `efficientnet_b0_backbone_frozen_lr0.0001_batchSize32_best.pt` | No | Train first with `python pretrained.py --freeze-backbone --epochs 10`, then evaluate |

Retraining the frozen model produces a new checkpoint, so its results may differ from the reported frozen rows.

`training_curves_custom_cnn_untuned.png` (Adam, 15 epochs) and `training_curves_custom_cnn_adamw.png` (AdamW, 35 epochs, no cosine schedule) record earlier Custom CNN tuning stages. The current training code always uses AdamW with a cosine schedule, so these two figures are not regenerated by the commands above.

Detailed neural network architecture guidelines, training loops, and transfer learning instructions are documented in [docs/Module C development roadmap.md](docs/Module%20C%20development%20roadmap.md).

---

## 5. Benchmark Results

Experimental results logged in [results.csv](results.csv):

### Validation Split Benchmarks

| Model | Module | Config | Balanced Accuracy | Accuracy | Macro F1 | Runtime (s) |
|---|---|---|---|---|---|---|
| Random Forest | A | rf_resize_direct | 0.2740 | 0.6614 | 0.2752 | 1.88 |
| Random Forest | A | rf_resize_letterbox | 0.2519 | 0.6418 | 0.2498 | 1.95 |
| Random Forest | A | rf_resize_centercrop | 0.2704 | 0.6496 | 0.2777 | 1.98 |
| Logistic Regression | B | default | 0.2875 | 0.3726 | 0.2274 | 0.02 |
| KNN | B | default | 0.1796 | 0.6437 | 0.1666 | 0.01 |
| SVM | B | default | 0.3169 | 0.5056 | 0.2737 | 2.82 |
| Random Forest | B | default | 0.2735 | 0.6601 | 0.2809 | 1.71 |
| Logistic Regression | B | tuned_{'classifier__C': 0.01, 'classifier__penalty': 'l1', 'classifier__solver': 'saga'} | 0.3078 | 0.2980 | 0.2134 | 37.82 |
| KNN | B | tuned_{'classifier__n_neighbors': 3, 'classifier__weights': 'distance'} | 0.1954 | 0.6339 | 0.1923 | 0.83 |
| SVM | B | tuned_{'classifier__C': 1.0, 'classifier__kernel': 'rbf'} | 0.3169 | 0.5056 | 0.2737 | 58.37 |
| Random Forest | B | tuned_{'max_depth': 10, 'min_samples_split': 5, 'n_estimators': 200} | 0.3505 | 0.5809 | 0.3179 | 20.98 |
| Custom CNN (historical, stage 1) | C | default_adam_lr0.001_BatchSize32_ep15 | 0.5222 | - | - | 1377.18 |
| Custom CNN | C | adamw_lr0.001_BatchSize32_ep35_cosine1cycle_val | 0.5981 | 0.6195 | 0.4830 | 17.32 |
| EfficientNetB0 (frozen) | C | backbone_frozen_lr0.0001_batchSize32_val | 0.4928 | 0.5927 | 0.4093 | 20.47 |
| EfficientNetB0 (unfrozen) | C | backbone_unfrozen_lr0.0001_batchSize32_val | 0.7712 | 0.7931 | 0.6913 | 21.03 |

### Test Benchmarks

| Model | Module | Config | Balanced Accuracy | Accuracy | Macro F1 | Runtime (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | B | test_tuned_{'classifier__C': 0.01, 'classifier__penalty': 'l1', 'classifier__solver': 'saga'} | 0.3108 | 0.3129 | 0.2149 | 37.74 |
| KNN | B | test_tuned_{'classifier__n_neighbors': 3, 'classifier__weights': 'distance'} | 0.1819 | 0.6585 | 0.1829 | 0.78 |
| SVM | B | test_tuned_{'classifier__C': 1.0, 'classifier__kernel': 'rbf'} | 0.3244 | 0.5087 | 0.2750 | 66.97 |
| Random Forest | B | test_tuned_{'max_depth': 10, 'min_samples_split': 5, 'n_estimators': 200} | 0.2952 | 0.5666 | 0.2685 | 21.84 |
| Custom CNN | C | adamw_lr0.001_BatchSize32_ep35_cosine1cycle_test | 0.6162 | 0.6112 | 0.4599 | 19.54 |
| EfficientNetB0 (frozen) | C | backbone_frozen_lr0.0001_batchSize32_test | 0.5217 | 0.6039 | 0.4068 | 17.04 |
| EfficientNetB0 (unfrozen) | C | backbone_unfrozen_lr0.0001_batchSize32_test | 0.8023 | 0.7770 | 0.6851 | 20.42 |

Runtime for Module C rows with a `_val` or `_test` suffix is checkpoint evaluation time on that split. The `default_adam_lr0.001_BatchSize32_ep15` row records training time.

The `default_adam_lr0.001_BatchSize32_ep15` row is a historical first tuning stage of the Custom CNN (Adam, 15 epochs). The current code cannot reproduce it. See the tuning history in [docs/Module C development roadmap.md](docs/Module%20C%20development%20roadmap.md).

The cross-model summary (including BCC recall and a naive majority baseline) is in `figures/benchmarks/benchmark_table.csv`, with a rendered table and balanced accuracy chart alongside it.

---

## 6. Documentation Index

- [docs/Module A development roadmap.md](docs/Module%20A%20development%20roadmap.md): Split specification, preprocessing reference configuration, leakage rules, interface contracts, and resize benchmark
- [docs/Module B development roadmap.md](docs/Module%20B%20development%20roadmap.md): Classical model configurations, search spaces, evaluation policy, and success targets
- [docs/Module C development roadmap.md](docs/Module%20C%20development%20roadmap.md): Deep model architectures, training configuration, evaluation policy, success targets, and Custom CNN tuning history
- [docs/Project Proposal.md](docs/Project%20Proposal.md): Project proposal, clinical motivation, and evaluation criteria
- [docs/project_management.md](docs/project_management.md): Final report writing map, checkpoint gates, course grading standards, and team responsibility breakdown

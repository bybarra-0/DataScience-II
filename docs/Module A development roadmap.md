# Module A Development Roadmap: Data Partitioning, Preprocessing, and Data Loading

Authoritative source: [readme.md](../readme.md)  
Implementation files: [data.py](../data.py), [preprocess.py](../preprocess.py), shared constants in [config.py](../config.py)  
Dependency flow: Shared infrastructure -> Module A -> Module B and Module C

---

## 1. Purpose and Scope

Module A provides the leak-free data foundation for the benchmark. It partitions HAM10000 into frozen splits, produces the exploratory figures, supplies PCA features to Module B, streams image tensors to Module C, and runs a resize-strategy benchmark that justifies the image geometry used downstream.

Out of scope: model training and tuning (Modules B and C). Metadata columns (`age`, `sex`, `localization`) are used only for exploration and reporting, never as model inputs, so the benchmark stays vision-only.

---

## 2. Dependencies

| Consumes | Provides to |
|---|---|
| HAM10000 metadata CSV and image archives (Harvard Dataverse) | Module B: classical feature arrays |
| Shared constants in [config.py](../config.py): class order, seed, image size, paths | Module C: PyTorch data loaders and class weights |
| [`compute_metrics`](../metrics.py) for the resize benchmark | All modules: frozen split manifest |

---

## 3. Reference Configuration

Every value below is required to reproduce the reported results.

| Area | Setting |
|---|---|
| Random seed | 67 |
| Class order | `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc` (alphabetical, shared by every module) |
| Split ratio | 70 / 15 / 15 (train / val / test) |
| Split grouping | By `lesion_id`, so no lesion appears in more than one split |
| Split stratification | By `dx` at the lesion level, with the 30 percent holdout divided evenly into val and test |
| Resulting split sizes | train 6986 images (5229 lesions), val 1527 (1120), test 1502 (1121) |
| Age imputation | Median of the train split only (57 missing values, median 50) |
| Classical features | Each image converted to 64x64 grayscale, flattened, and projected by PCA to 64 components |
| PCA fitting | Train split only, seed 67, transformer persisted and reused for val and test |
| Deep input geometry | Direct resize to 224x224 RGB (the best strategy in the resize benchmark) |
| Deep normalization | ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]` |
| Train augmentation | Random horizontal flip, random vertical flip, random rotation by a multiple of 90 degrees, random scaling from 0.95 to 1.05 |
| Excluded augmentation | Color jitter (hue and saturation are diagnostic), and artifact removal such as hair inpainting (clinical artifacts are kept to test robustness) |
| Val and test transforms | Deterministic resize and normalization only |
| Class weights | Inverse frequency on the train split: `n_train / (7 * count_class)` |
| Resize benchmark model | Random Forest, 100 trees, `class_weight="balanced"`, seed 67 |

---

## 4. Phases

### Phase 1: Ingestion, Verification, and Partitioning
- Objective: obtain all images and a frozen, leak-free split.
- Deliverables: a verified image directory and the split manifest [splits/splits.csv](../splits/splits.csv).
- Acceptance criteria:
  - All 10015 images exist on disk and are non-empty.
  - No `lesion_id` appears in more than one split.
  - The manifest is committed, and every module reads splits from it.

### Phase 2: Metadata Cleaning
- Objective: clean the metadata used for exploration without leaking held-out statistics.
- Deliverable: a cleaning routine that returns metadata with no missing `age` values.
- Acceptance criteria: the imputation value is computed from the train split only, and zero missing values remain.

### Phase 3: Exploratory Figures
- Objective: document class imbalance and the visual appearance of each class.
- Deliverables: a class distribution plot broken down by split, and a one-image-per-class sample grid drawn from the train split.
- Acceptance criteria: both figures are written to the data figures folder (section 6) with classes in canonical order.

### Phase 4: Classical Feature Pipeline (for Module B)
- Objective: give classical models a tractable, leak-free feature space. Raw 224x224 RGB images have 150528 dimensions, which is impractical for SVM, KNN, and cross-validated grid search.
- Deliverables: PCA features for all three splits, the persisted PCA transformer, and on-disk feature caches.
- Acceptance criteria:
  - PCA is fitted on the train split only, and val and test are projected without refitting.
  - Repeated calls load from cache instead of re-reading images.
  - Output shapes and types follow section 5.

### Phase 5: Deep Learning Data Pipeline (for Module C)
- Objective: stream images on demand so the full dataset never sits in memory.
- Deliverables: a dataset class and a loader factory.
- Acceptance criteria:
  - Augmentation applies to the train split only, and val and test are deterministic.
  - Batch shapes, types, and label encoding follow section 5.

### Phase 6: Resize Strategy Benchmark
- Objective: choose the image geometry for the deep pipeline with evidence.
- Strategies compared:
  1. Direct resize: stretch 600x450 to 224x224 (distorts aspect ratio).
  2. Letterbox: scale while preserving 4:3 and pad with black borders to 224x224.
  3. Center crop: crop the central 450x450 square, then resize to 224x224.
- Method: each strategy is converted to 64x64 grayscale, gets its own train-fitted 64-component PCA, and is scored by the reference Random Forest on the val split.
- Deliverable: three rows in `results.csv` under module `A`, with configs `rf_resize_direct`, `rf_resize_letterbox`, and `rf_resize_centercrop`.
- Acceptance criteria: identical model settings across strategies, and balanced accuracy, accuracy, macro F1, and fit runtime recorded for each.

---

## 5. Interface Contracts

| Interface | Inputs | Output | Consumer |
|---|---|---|---|
| [`get_split`](../data.py) | split name (`train`, `val`, `test`) or none | metadata rows for that split from the frozen manifest | All modules |
| [`get_class_weights`](../data.py) | `as_tensor` flag | 7 inverse-frequency weights in canonical class order, as a dict or a `float32` tensor | Module C |
| [`get_classical_data`](../preprocess.py) | split name, `force_recompute` flag | `X`: `(N, 64)` `float32`, and `y`: `(N,)` string labels using canonical class names | Module B |
| [`HAM10000Dataset`](../preprocess.py) | split name, optional transform | items of `(image, label)`: image `(3, 224, 224)` `float32`, label `int64` index 0 to 6 | Module C |
| [`get_deep_loader`](../preprocess.py) | split name, batch size (default 32), shuffle flag | batches of images `(B, 3, 224, 224)` `float32` and labels `(B,)` `int64` | Module C |
| [`dummy_batch`](../preprocess.py) | batch size, modality (`deep` or `classical`) | synthetic arrays with the shapes above, for integration tests before real data is available | Modules B and C |

Label encoding rationale: scikit-learn accepts string targets directly, and passing labels in canonical order to the metrics prevents axis misalignment. PyTorch cross-entropy requires integer targets, and string labels cannot be batched onto a GPU.

---

## 6. Outputs

| Artifact | Location |
|---|---|
| Split manifest | `splits/splits.csv` |
| Persisted PCA transformer | `models/baselines/pca_64.joblib` |
| Classical feature caches | `data/classical_features_{train,val,test}.npz` |
| Class distribution figure | `figures/data/class_distribution.png` (`DATA_FIGURES_DIR`) |
| Sample inspection figure | `figures/data/sample_inspection.png` (`DATA_FIGURES_DIR`) |
| Resize benchmark rows | [results.csv](../results.csv), module `A` |

The `results.csv` schema is shared by all modules: `model_name`, `module`, `config`, `balanced_accuracy`, `accuracy`, `macro_f1`, `runtime_s`. Balanced accuracy is the macro-averaged per-class recall, so a separate macro recall column is not kept.

Commands that produce these outputs are listed in the [readme](../readme.md).

---

## 7. Evaluation Policy

- The resize benchmark fits on the train split and scores on the val split only.
- Module A never uses the test split.

---

## 8. Success Targets

- Zero lesion overlap between splits.
- Every image readable, and zero missing `age` values after cleaning.
- All fitted transformations (PCA, imputation, class weights) derived from the train split only.

---

## 9. Known Limitations

- Re-running the resize benchmark appends three new rows instead of updating the existing ones, so repeated runs create duplicates in `results.csv`.
- Recomputing the train features refits the PCA, but cached val and test features are not rebuilt automatically. They must also be recomputed, or they stay projected with the previous PCA.

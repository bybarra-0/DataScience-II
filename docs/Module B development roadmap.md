# Module B Development Roadmap: Classical Machine Learning Baselines

Authoritative source: [readme.md](../readme.md)  
Implementation file: [baselines.py](../baselines.py)  
Dependency flow: Shared infrastructure -> Module A -> Module B

---

## 1. Purpose and Scope

Module B establishes how far classical machine learning gets on HAM10000 when given compact image features. It provides the reference point that Module C deep models are compared against.

Models in scope:
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Random Forest

Out of scope: feature extraction (Module A) and deep models (Module C).

---

## 2. Dependencies

| Consumes | Purpose |
|---|---|
| [`get_classical_data`](../preprocess.py) (Module A) | `(N, 64)` `float32` PCA features and string labels per split |
| [config.py](../config.py) | Canonical class order, seed, results path, figure folders |
| [`compute_metrics`](../metrics.py) | Balanced accuracy, accuracy, macro F1, per-class recall |
| [`dummy_batch`](../preprocess.py) | Synthetic `(N, 64)` features for pipeline checks before real features exist |

---

## 3. Reference Configuration

Every value below is required to reproduce the reported results.

### Shared settings

| Setting | Value |
|---|---|
| Random seed | 67 |
| Feature scaling | Standardization (zero mean, unit variance) for Logistic Regression, KNN, and SVM. None for Random Forest. |
| Class imbalance handling | `class_weight="balanced"` for Logistic Regression, SVM, and Random Forest. KNN has no class weighting option. |
| Cross-validation | 5-fold stratified, shuffled, seed 67, on the train split only |
| Tuning score | Balanced accuracy |
| Final tuned model | Best grid configuration refitted on the full train split |

### Default configurations

| Model | Settings |
|---|---|
| Logistic Regression | Library defaults (`C=1.0`, L2 penalty), `max_iter=2000`, `tol=1e-2` |
| KNN | Library defaults (5 neighbors, uniform weights) |
| SVM | Library defaults (`C=1.0`, RBF kernel) |
| Random Forest | Library defaults (100 trees) |

### Search spaces

| Model | Grid |
|---|---|
| Logistic Regression | `C` in {0.01, 0.1, 1.0, 10.0}, penalty in {L1, L2}, solver `saga` |
| KNN | `n_neighbors` in {3, 5, 7, 11, 15, 21, 25}, weights in {uniform, distance} |
| SVM | `C` in {0.1, 1.0, 10.0}, kernel in {linear, RBF} |
| Random Forest | `n_estimators` in {100, 200}, `max_depth` in {none, 10, 20}, `min_samples_split` in {2, 5, 10} |

---

## 4. Phases

### Phase 1: Pipeline Construction
- Objective: build one estimator per model that applies the scaling and class weighting rules in section 3.
- Deliverable: four estimators that accept Module A features directly.
- Acceptance criteria: each estimator trains and predicts on synthetic features from `dummy_batch` before real data is used.

### Phase 2: Untuned Baselines
- Objective: measure each model with default settings.
- Deliverables: one validation result row per model, and one validation confusion matrix per model.
- Acceptance criteria: models are fitted on train and scored on val, and fit runtime is recorded.

### Phase 3: Hyperparameter Optimization
- Objective: find the best configuration per model without touching val or test.
- Deliverables: one tuned validation result row per model (the config string records the selected parameters), and one tuned validation confusion matrix per model.
- Acceptance criteria: the search uses cross-validation inside the train split only, and runtime includes the full search.

### Phase 4: Final Test Evaluation
- Objective: report held-out performance for the tuned models.
- Deliverables: one test result row and one test confusion matrix per model.
- Acceptance criteria: the tuned configuration is selected exactly as in Phase 3 (the search is repeated with the same seed), then scored once on test.

### Phase 5: Error Analysis
- Objective: show where each model confuses classes, with attention to the malignant classes `mel` and `bcc`.
- Deliverable: the confusion matrices from Phases 2 to 4, used for the per-class discussion in the report.

---

## 5. Interface Contracts

| Interface | Role |
|---|---|
| Command line | Select model (`lr`, `knn`, `svm`, `rf`, or `all`), tuning on or off, and evaluation split. Exact commands are in the [readme](../readme.md). |
| [`log_baseline_result`](../baselines.py) | Writes one row to `results.csv` per model and config, updating the existing row on re-runs |
| [`export_confusion_matrix`](../baselines.py) | Writes a count heatmap in canonical class order to the classical confusion matrix folder for the given split |

---

## 6. Outputs

| Artifact | Location |
|---|---|
| Result rows | [results.csv](../results.csv), module `B`, config `default`, `tuned_{params}`, or `test_tuned_{params}` |
| Validation confusion matrices | `figures/classical/confusion_matrices/val/cm_{model}_{default,tuned}.png` (`CLASSICAL_CM_DIR`) |
| Test confusion matrices | `figures/classical/confusion_matrices/test/cm_{model}_test_tuned.png` (`CLASSICAL_CM_DIR`) |

A row is identified by model name and config. Re-running the same configuration replaces its row instead of adding a new one.

---

## 7. Evaluation Policy

- Fitting and hyperparameter search use the train split only.
- Model and configuration comparison uses the val split.
- The test split is used once, for the final tuned models only.

---

## 8. Success Targets

- Every model exceeds the majority-class baseline on balanced accuracy (1/7 = 0.1429, the score of always predicting `nv`).
- Per-class recall for `mel` and `bcc` is reported for every tuned model.

Revision note: the original target was to exceed the majority-class raw accuracy of about 67 percent. It was replaced because the project proposal states that raw accuracy cannot measure success on this imbalanced dataset, and because the balanced class weighting deliberately trades raw accuracy for minority-class recall.

---

## 9. Known Limitations

- The test-once rule is a policy, not a safeguard. Re-running the test evaluation overwrites the test rows and confusion matrices.
- Classical predictions are not saved, so per-class recall is available only from the confusion matrix figures.

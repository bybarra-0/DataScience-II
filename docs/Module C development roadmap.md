# Module C Development Roadmap: Deep Learning Architectures

Authoritative source: [readme.md](../readme.md)  
Implementation files: [model.py](../model.py) (Custom CNN, shared training and evaluation) and [pretrained.py](../pretrained.py) (EfficientNetB0)  
Dependency flow: Shared infrastructure -> Module A -> Module C

---

## 1. Purpose and Scope

Module C measures how much convolutional neural networks improve on the classical baselines, and whether transfer learning beats training from scratch.

Models in scope:
1. Custom CNN trained from scratch.
2. EfficientNetB0 pretrained on ImageNet, in two transfer strategies:
   - Frozen: only the classification head is trained.
   - Unfrozen (fine-tuned): the whole network is trained.

Out of scope: data partitioning and image loading (Module A) and classical models (Module B).

---

## 2. Dependencies

| Consumes | Purpose |
|---|---|
| [`get_deep_loader`](../preprocess.py) (Module A) | Batches of `(B, 3, 224, 224)` `float32` images and `(B,)` `int64` labels |
| [`get_class_weights`](../data.py) (Module A) | Inverse-frequency class weights for the loss |
| [config.py](../config.py) | Canonical class order, seed, results path, figure and prediction folders |
| [`compute_metrics`](../metrics.py) | Balanced accuracy, accuracy, macro F1, per-class recall from integer predictions |
| [`dummy_batch`](../preprocess.py) | Synthetic image batches for shape and backward-pass checks before real data is used |

---

## 3. Reference Configuration

Every value below is required to reproduce the reported results.

### Architectures

| Model | Specification |
|---|---|
| Custom CNN | 4 convolutional blocks with 32, 64, 128, and 256 channels. Each block: 3x3 convolution (stride 1, padding 1), batch normalization, ReLU, 2x2 max pooling. Then global average pooling, dropout 0.3, a 128-unit fully connected layer with ReLU, dropout 0.3, and a 7-class output layer producing raw logits. |
| EfficientNetB0 | Torchvision EfficientNetB0 with ImageNet weights (`IMAGENET1K_V1`). The final linear layer of the classifier is replaced with a 7-class layer. |
| EfficientNetB0 frozen | Gradients disabled for all backbone (feature extractor) parameters. The classifier head is trained. |
| EfficientNetB0 unfrozen | All parameters trained. |

### Training

| Setting | Custom CNN | EfficientNetB0 (both variants) |
|---|---|---|
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-2 | AdamW, learning rate 1e-4, weight decay 1e-2 |
| Learning rate schedule | Cosine annealing over the full epoch budget, stepped once per epoch | same |
| Epochs | 35 | 10 |
| Batch size | 32 | 32 |
| Loss | Cross-entropy weighted by the Module A inverse-frequency class weights | same |
| Early stopping | Stop after 15 epochs without improvement in val balanced accuracy | same |
| Checkpoint selection | Keep the weights with the highest val balanced accuracy | same |
| Random seed | 67 | 67 |

---

## 4. Phases

### Phase 1: Custom CNN Architecture
- Objective: a from-scratch convolutional baseline.
- Deliverable: a network matching the Custom CNN specification in section 3.
- Acceptance criteria: a synthetic batch from `dummy_batch` produces logits of shape `(batch_size, 7)`.

### Phase 2: Transfer Learning Models
- Objective: test whether ImageNet features transfer to dermatoscopic images, and whether fine-tuning the backbone adds value over training the head alone.
- Deliverables: a builder that returns the frozen or unfrozen EfficientNetB0 variant.
- Acceptance criteria: the frozen variant trains only the head, and both variants output 7-class logits.

### Phase 3: Training Loop with Imbalance Handling
- Objective: train every model with the shared configuration in section 3.
- Deliverables: one best checkpoint per model, one training curve figure per model, and one val result row per model.
- Acceptance criteria:
  - Class-weighted loss is used for every model.
  - Train loss, val loss, and val balanced accuracy are recorded every epoch.
  - The saved checkpoint is the epoch with the highest val balanced accuracy.

### Phase 4: Checkpoint Evaluation
- Objective: score each best checkpoint on val and, once, on test.
- Deliverables: per model and split, one result row, one confusion matrix figure (counts and per-class recall), and one saved prediction array.
- Acceptance criteria: evaluation uses the saved checkpoint, not the final training epoch, and the confusion matrices use canonical class order.

### Phase 5: Error Analysis
- Objective: explain where each model fails, with attention to the malignant classes `mel` and `bcc`.
- Deliverable: per-class recall from the confusion matrices and saved predictions, used for the report discussion.

---

## 5. Interface Contracts

| Interface | Role |
|---|---|
| Command line | Train or evaluate each model, select the evaluation split, toggle the backbone freeze. Exact commands are in the [readme](../readme.md). |
| [`train_and_evaluate`](../model.py) | Shared training loop: takes a model, a name, a config label, and train and val loaders, and returns a summary with the best epoch, best val metrics, and checkpoint path |
| [`evaluation_checkpoint`](../model.py) | Loads a saved checkpoint, scores one split, and writes the result row, confusion matrix, and predictions |
| [`log_deep_result`](../model.py) | Writes one row to `results.csv` per model and config, updating the existing row on re-runs |

---

## 6. Outputs

| Artifact | Location |
|---|---|
| Best checkpoints | `models/deep/{model}_{config}_best.pt` |
| Training curves | `figures/deep/training_curves/training_curves_{custom_cnn_cosine, efficientnet_b0_frozen, efficientnet_b0_unfrozen}.png` (`DEEP_CURVES_DIR`) |
| Confusion matrices | `figures/deep/confusion_matrices/cm_{custom_cnn, efficientnet_b0_frozen, efficientnet_b0_unfrozen}_{val,test}.png` (`DEEP_CM_DIR`) |
| Prediction arrays | `results/predictions/{model}_{config}_{split}_preds.npz` holding `y_true` and `y_pred` (`PREDICTIONS_DIR`) |
| Result rows | [results.csv](../results.csv), module `C`, config `{config}_val` or `{config}_test` |

Config labels encode the reproducing settings: `adamw_lr0.001_BatchSize32_ep35_cosine1cycle` for the Custom CNN, and `backbone_{frozen,unfrozen}_lr0.0001_batchSize32` for EfficientNetB0.

---

## 7. Evaluation Policy

- Training, learning rate scheduling, early stopping, and checkpoint selection use the train and val splits only.
- The test split is used once, for the final checkpoint of each model.

---

## 8. Success Targets

- Exceed classical baseline performance across all seven diagnostic categories.
- Balanced accuracy above 70 percent on held-out splits.
- Recall above 75 percent on `mel` and on `bcc`, the malignant classes where false negatives matter most.

---

## 9. Tuning History (Custom CNN)

The reported Custom CNN result comes from the third tuning stage. The first two stages are kept as historical evidence of the tuning process. The current code cannot reproduce them, because its optimizer and schedule are fixed to the stage 3 settings.

| Stage | Settings | Record | Reproducible with current code |
|---|---|---|---|
| 1. Untuned | Adam, learning rate 1e-3, reduce-on-plateau schedule (factor 0.3, patience 3), early stopping patience 7, single dropout 0.25 before a direct 7-class output, 15 epochs, batch size 32 | `results.csv` row `default_adam_lr0.001_BatchSize32_ep15`, figure `training_curves_custom_cnn_untuned.png` | No |
| 2. AdamW | AdamW, learning rate 1e-3, batch size 32, 35 epochs, no cosine schedule. Other settings were not committed and are unknown. | Checkpoint `Custom_CNN_adamw_lr0.001_BatchSize32_ep35_best.pt`, figure `training_curves_custom_cnn_adamw.png`, no `results.csv` row | No |
| 3. AdamW + cosine | Section 3 reference configuration | `results.csv` rows `..._cosine1cycle_val` and `..._cosine1cycle_test` | Yes |

---

## 10. Known Limitations

- Frozen backbone and batch normalization: the frozen variant disables gradients for backbone weights, but the backbone's batch normalization layers stay in training mode during training. Their running mean and variance therefore adapt to HAM10000. The frozen variant is a frozen-weights feature extractor, not a fully fixed one, and its results should be read that way.
- Row runtime meaning: training writes the `_val` row with total training time. A later checkpoint evaluation on val overwrites that row with evaluation time. Reported `_val` and `_test` runtimes are evaluation times.
- The test-once rule is a policy, not a safeguard. Re-running a test evaluation overwrites its row, confusion matrix, and predictions.
- Test predictions for the frozen EfficientNetB0 are not in `results/predictions/`. Re-running its test evaluation regenerates them, but that counts as a second use of the test split.

# Training and evaluation

Install the optional offline model-training dependencies, after `uv sync`:

```sh
uv sync --locked --group ml
```

A supported closed-set flat-classification run requires an ingested Parquet manifest, preprocessed normalized-intensity arrays, and a versioned group-disjoint train/validation/calibration/test split. For example:

```sh
uv run sar-platform train \
  --manifest data/manifests/samples.parquet \
  --split-manifest data/splits/connected-vessel-duplicate-v2-seed-42.parquet \
  --processed-dir data/processed/fusar-v1 \
  --architecture resnet18 --label category_id --device auto
```

The trainers use a single-channel encoder and AdamW. `--architecture sar_small_cnn` selects the platform's small learned CNN; other architecture values are resolved by timm. `--loss-type` selects ordinary cross-entropy, weighted cross-entropy (the default), or focal loss. `--label-smoothing` configures smoothing; `--class-balanced-sampling` enables replacement sampling with inverse training-frequency weights. `--pretrained` requests the selected timm model's pretrained initialization and may download weights; the default is training from scratch. `--scheduler` selects no schedule, cosine annealing or validation-loss plateau reduction. `--gradient-accumulation-steps` accumulates microbatches before each optimizer update. `--mixed-precision` enables CUDA float16 autocast and gradient scaling; CPU and MPS runs use full precision. `--augmentation` selects one training-only condition: `none`, bounded `intensity` gain/offset, unit-mean Gamma `speckle`, `rot90`, bounded reflection-padded `translate`, or `context_mask` that replaces one randomly selected border strip with that image's median intensity. These are experimental perturbations; geometric transformations, context masking, and the approximate speckle model may not preserve acquisition physics or labels. Every setting and the per-epoch learning rate are recorded in the run report and MLflow. Validation-loss early stopping uses the validation partition; a distinct calibration partition fits temperature scaling. Device selection supports automatic CUDA, Apple MPS, or CPU selection. Checkpoints, a sample-ID-only prediction artifact, and `metrics.json` are written under a unique run directory beneath `artifacts/models/`. The `latest-checkpoint.pt` file is updated atomically after each completed epoch and retains optimizer, scheduler, scaler and early-stopping state. Both flat and hierarchical trainers resume with `--resume-from artifacts/models/<run-id>/latest-checkpoint.pt`; the architecture, data/split fingerprints, seed and training configuration including the total epoch count must match. `model.pt` remains the best validation-loss checkpoint for evaluation and export. MLflow tracks each run in SQLite by default (`mlflow.db`) and copies metrics, model checkpoints, and prediction bundles into its artifact store. Set `MLFLOW_TRACKING_URI` to use an explicitly configured tracking server.

Before training, it verifies sample joins, split partitions, vessel-group and exact-checksum isolation, per-class training support, and the presence of processed arrays. It chooses eligible labels from training sample and vessel-group support only. Labels absent from training remain unscored instead of being classified as unknown. Calibration can report unavailable if its partition lacks sufficient eligible class support. The report contains the source manifest and split hashes, per-class sample and vessel support, training history, and closed-set metrics. Labels absent from training are left unscored and counted by partition; they are not presented as open-set detections.

No training result or model artifact is committed. The local workspace now has one imported archive and initial exploratory runs. Two `sar_small_cnn` runs used the same connected vessel/duplicate split, seeds 42 and 43, five epochs, 64-pixel inputs, CPU, and a 50-sample/50-vessel training support floor; both covered category codes 1, 4, 7, 12, and 14. The held-out test cohort had 464 samples. Accuracy was 0.394 and 0.386, respectively; macro-F1 was 0.280 and 0.294. A same-split classical intensity/profile logistic-regression run had 0.373 accuracy and 0.308 macro-F1. The benchmark report is at `artifacts/reports/model-benchmark-fusar-v1-seed-42.json`; it has two CNN seeds but only one classical seed, so the classical run has no seed interval. These are small initial baselines, not a complete experimental matrix or research conclusion.

The flat CNN checkpoint was exported to ONNX with a maximum absolute parity error of `7.9e-07`; a local Rust API smoke request returned a prediction for a held-out sample. PCA embeddings, acquisition-condition summaries, a long-tail report, and one integrated-gradients artifact were also generated from this run. All run artifacts are ignored local files and are not committed. The downloaded archive has no non-ship samples and strict whole-category open-set splitting currently fails because vessel IDs connect categories; consequently, ship-versus-non-ship, hierarchical object-head, and unknown-category experiments remain unavailable for this archive. See [dataset snapshot and observed counts](dataset.md#local-acquisition-snapshot-2026-12-02).

The trainers support closed-set flat and multi-head hierarchical classification, temperature scaling on the dedicated calibration partition, and flat open-set evaluation when a valid unknown-category split exists. Flat and hierarchical checkpoints can be exported to versioned ONNX artifacts with `sar-platform export-model <run-directory>`; the exporter checks parity against ONNX Runtime on CPU before writing the model contract. Generate a report-backed model card with `sar-platform model-card <run-directory>`. Rust inference serves both flat and hierarchical contracts; hierarchical decoding respects the category-to-subcategory parent map. Pretrained initialization is optional and disabled by default. Optical-image pretraining does not establish suitability for SAR imagery; record and evaluate it as a separate experimental condition.

## Conventional baseline

`uv run --group ml sar-platform train-classical` fits a standardized, class-weighted logistic regression to fixed intensity distribution, row/column profile, gradient-orientation, and radial-profile features. Feature extraction has no learned stage. It uses the same train-only class eligibility and immutable split checks as the neural classifiers, fits temperature calibration on the separate calibration partition, records held-out metrics and MLflow provenance, and saves a local `model.joblib`. The features are descriptive summaries of normalized intensity, not calibrated SAR measurements. This baseline has not been run on FUSAR-Ship in this repository.

## Hierarchical baseline

The multi-head baseline shares a timm encoder across ship/non-ship, primary-category, and category-qualified subcategory heads. Run it on the same immutable split used by the flat baseline:

```sh
uv run --group ml sar-platform train-hierarchical \
  --manifest data/manifests/samples.parquet \
  --split-manifest data/splits/connected-vessel-duplicate-v2-seed-42.parquet \
  --processed-dir data/processed/fusar-v1 \
  --architecture resnet18 --device auto
```

Class eligibility uses training sample counts and distinct known vessel groups. Labels below that floor are masked from the relevant head; non-ships remain available to the object head. The hierarchical model uses a separate conditional subtype head for each parent, with inverse-frequency weights fit from training examples only. The report records parent-specific calibration-partition temperature fits where child support permits, subtype metrics conditioned on the true parent, taxonomy-constrained predictions under the predicted parent, and separate test artifacts. This remains a closed-set experiment and does not evaluate unseen-class rejection.

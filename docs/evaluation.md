# Evaluation

Training reports retain held-out sample counts, accuracy, balanced accuracy, top-2 accuracy, Matthews correlation, weighted F1, per-class precision/recall/F1 and confusion matrices. Hierarchical reports additionally compare subtype predictions conditioned on the true parent with taxonomy-constrained decoding under the predicted parent, and record parent-linked category/subcategory results. Flat reports include calibration metrics and, for the explicit unknown-category protocol, AUROC, AUPR, false rejection, unknown rejection recall, FPR at 95% unknown TPR, OSCR curves and risk-coverage curves. Open-set curves use known test classification correctness and the method-specific rejection scores; thresholds are still selected only from validation data.

No report is generated from published reference counts or synthetic model predictions. Training checks sample-manifest and split fingerprints and saves sample-ID-indexed prediction artifacts. Test results are for the run's recorded cohort; compare only runs with compatible split and label spaces.

Generate a matched multi-seed category benchmark from completed run directories:

```sh
uv run sar-platform benchmark-runs \
  artifacts/models/RUN_SEED_1 artifacts/models/RUN_SEED_2 \
  --manifest data/manifests/samples.parquet \
  --output artifacts/reports/model-benchmark.json \
  --bootstrap-replicates 2000 --seed 42
```

The Make target accepts the same paths through a space-separated variable: `make benchmark-runs RUN_DIRS="artifacts/models/RUN_SEED_1 artifacts/models/RUN_SEED_2"`.

The command requires matching dataset and split fingerprints, scored sample IDs, target labels, and the complete eligible category set. It groups runs by recorded training configuration and requires distinct seeds within each configuration. Its two-stage bootstrap resamples seeds and vessel groups; samples without a verified vessel identity fall back to sample-level units and are counted. It reports category accuracy and leaves intervals unavailable when there are too few seeds or independent groups. Efficiency metrics are included only when matching profiles are present. The `/benchmark` view reads only generated reports under `artifacts/reports`.

To add inference cost to the same report, profile every run on the same host and runtime with matching input and batch sizes:

```sh
uv run --group ml sar-platform profile-model artifacts/models/<run-id> \
  --processed-dir data/processed/fusar-v1 --batch-size 1
```

Profiles are joined only when their run ID and checkpoint digest match the benchmark inputs, and their recorded test samples belong to the scored cohort. The report adds mean per-sample median and p95 latency, throughput, checkpoint size, and a Pareto frontier for mean accuracy versus median latency when all configurations share a profiling context. Profiles from different devices, runtimes, or input shapes are not ranked together. Profiling remains hardware-specific and does not replace uncertainty intervals. A model-promotion registry is not implemented. Acquisition-condition intervals are available through [research analysis](research-analysis.md), and those are descriptive test-cohort summaries rather than universal uncertainty estimates.

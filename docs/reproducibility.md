# Reproducibility

Dependency versions are recorded in `uv.lock`, `pnpm-lock.yaml` and `Cargo.lock`. Python commands accept explicit seeds; training artifacts record dataset-manifest and split fingerprints, label eligibility, configuration and software metadata. Split manifests are immutable inputs to training. Calibration uses its own partition; test results do not select checkpoints or thresholds.

## Local sequence

```bash
make setup
uv run sar-platform ingest --source data/raw
uv run sar-platform preprocess --help
uv run sar-platform taxonomy --help
uv run sar-platform split --manifest data/manifests/samples.parquet --seed 42
uv run sar-platform split-random --manifest data/manifests/samples.parquet --seed 42
uv run --group ml sar-platform train --help
uv run --group ml sar-platform model-card --help
uv run sar-platform evaluate artifacts/models/<run-id>
uv run sar-platform evaluate-openset artifacts/models/<run-id>
uv run --group ml sar-platform calibrate artifacts/models/<run-id>
make test
make lint
make build
```

Consult each command's help for paths and required options before running it. Training writes held-out evaluation artifacts; `evaluate` validates and displays them, while `evaluate-openset` checks the explicit unknown-category report. `calibrate` refits flat temperature only from saved calibration-partition logits and refreshes an existing ONNX contract. Importing data, training a model and producing empirical reports require a locally obtained dataset and adequate compute. No generated test fixture is a research observation. GPU training is optional; the API uses CPU ONNX Runtime.

The experiment tracker is local MLflow. Artifact paths and hashes should be retained with each run. Browser route checks are provided through Playwright, but full route-by-route responsive inspection, an automated container integration test, and a complete multi-seed architecture benchmark are not yet provided.

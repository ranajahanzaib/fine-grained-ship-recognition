# Architecture

The repository separates offline data and model work (`ml/sar_platform`), the Rust HTTP and ONNX inference service (`crates/api`), and the Next.js research interface (`apps/web`). Source imagery belongs under `data/raw` and is not committed. Ingestion writes a Parquet sample manifest and JSON quality report under `data/manifests`.

The API exposes health and model metadata endpoints, plus flat and hierarchical ONNX inference when a verified model contract is configured. With no model contract, health reports the service as available and prediction endpoints return an explicit unavailable response. Contract version `1.0.0` records preprocessing inputs, class mappings, calibration, artifact hashes, and dataset and split fingerprints. Models and research artifacts are generated offline; none are bundled.

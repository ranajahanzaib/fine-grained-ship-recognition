# SAR Vessel Intelligence

SAR Vessel Intelligence is a research platform for fine-grained vessel recognition from Gaofen-3 synthetic aperture radar imagery. It combines local dataset ingestion, SAR preprocessing, leakage-aware evaluation, flat and hierarchical model training, open-set analysis, experiment tracking, ONNX export, Rust inference, and a Next.js research interface.

![SAR Vessel Intelligence Research Overview](docs/screenshots/overview.png)

The repository contains software, deterministic test fixtures, and interface screenshots. It does not contain the source dataset archive, original TIFF files, trained weights, or experiment prediction artifacts. No empirical benchmark result is claimed.

## Showcase

| Live Rust ONNX Inference & Attribution | Dual-Pane SAR Sample Inspector |
| --- | --- |
| ![Recognition Laboratory](docs/screenshots/recognition.png) | ![SAR Sample Inspector](docs/screenshots/sample-inspector.png) |
| _Closed-set ONNX inference via `sar-platform-api` with calibrated class probabilities and integrated-gradients attribution._ | _Synchronized source-TIFF display stretch and normalized-intensity model input with Viridis colormap, windowing, and metadata._ |

| Feature-Space Atlas (PCA) | Vessel Taxonomy & Acquisition Conditions |
| --- | --- |
| ![Feature-Space Atlas](docs/screenshots/feature-space.png) | ![Vessel Taxonomy](docs/screenshots/taxonomy.png) |
| _Train-fit PCA projection of learned encoder embeddings across vessel categories and split partitions._ | _Observed FUSAR-Ship category/subcategory treemap and support inventory._ |

![Acquisition-Condition Observatory](docs/screenshots/conditions.png)
_Held-out accuracy and group-bootstrap 95% confidence intervals across observed acquisition conditions (polarization mode)._

The screenshots show the research interface with locally acquired dataset examples and recorded artifacts. Their inclusion documents the software and does not grant rights to the underlying dataset; see [License and data](#license-and-data).

## License and data

The repository's software and original documentation are licensed under the [MIT License](LICENSE); see [NOTICE](NOTICE) for scope. The screenshots include rendered examples from the FUSAR-Ship data, whose rights are separate from this repository's software license. Obtain FUSAR-Ship from the [Fudan EMW Lab resource page](https://emwlab.fudan.edu.cn/resources/list.htm), review its access and redistribution terms, and cite Hou et al. (2020), DOI [10.1007/s11432-019-2772-5](https://doi.org/10.1007/s11432-019-2772-5). Read the [dataset guide](docs/dataset.md) before importing or sharing source data and derivatives.

## Requirements

- Node.js 22 and pnpm 10
- Python 3.11 or later and uv
- Stable Rust toolchain
- Docker Compose for the containerized services

Install the locked development dependencies:

```sh
make setup
```

Equivalent package-manager commands are `pnpm install --frozen-lockfile`, `uv sync --locked --all-groups`, and `cargo build --workspace --locked`.

## Import a local dataset

FUSAR-Ship download access is hosted by its source and is not automated. Run `make data-fetch` for the source link and import command. Keep source data local. For a downloaded ZIP archive:

```sh
uv run sar-platform import-archive /path/to/fusar-ship.zip --destination data/raw
uv run sar-platform ingest --source data/raw
uv run sar-platform preprocess --source data/raw --manifest data/manifests/samples.parquet
uv run sar-platform taxonomy --manifest data/manifests/samples.parquet
uv run sar-platform audit-duplicates --manifest data/manifests/samples.parquet --source data/raw
uv run sar-platform split --manifest data/manifests/samples.parquet --seed 42
```

The visual duplicate audit writes candidates for manual review; confirmed pairs can be joined into split groups with `--verified-near-duplicates data/manifests/near-duplicate-candidates.csv`. Unreviewed candidates do not affect splits. `uv run sar-platform split-random --seed 42` creates a leakage-prone, class-stratified comparison baseline. Use the connected-group `split` protocol for primary results.

Inspect `data/manifests/ingest-report.json`, the Parquet manifest, and the taxonomy inventory before training. The ingestion process validates TIFF decoding, records missing metadata as null, hashes source files, and pseudonymizes MMSI-derived vessel groups. It does not infer scene IDs or map source pixel spacing to range and azimuth. See the [dataset guide](docs/dataset.md), [preprocessing guide](docs/preprocessing.md), and [split protocol](docs/split-protocols.md).

## Train and evaluate

Training uses the ML dependency group and requires the imported manifest, processed arrays, and a compatible immutable split:

```sh
uv run --group ml sar-platform train \
  --manifest data/manifests/samples.parquet \
  --split-manifest data/splits/connected-vessel-duplicate-v2-seed-42.parquet \
  --processed-dir data/processed/fusar-v1 \
  --architecture resnet18 --label category_id --device auto
```

For a multi-head hierarchy, run `uv run --group ml sar-platform train-hierarchical --help`. Flat open-set evaluation requires a split made with `sar-platform split-open-set`; see the [training](docs/training.md), [hierarchical classification](docs/hierarchical-classification.md), and [open-set recognition](docs/open-set-recognition.md) guides. Training writes report-backed metrics, checkpoints, sample-ID-indexed predictions, and MLflow records under local artifact paths.

Training supports weighted or ordinary cross-entropy, focal loss, label smoothing, class-balanced sampling, optional `--pretrained` timm initialization, cosine or plateau learning-rate scheduling, gradient accumulation, optional CUDA mixed precision, epoch-boundary resume, and training-only intensity, speckle, rotation, translation, and context-mask ablations. These transforms require empirical validation for SAR imagery. Resume with `--resume-from artifacts/models/<run-id>/latest-checkpoint.pt` and the same training configuration. Evaluation is recorded during training; inspect it with `make evaluate RUN_DIR=artifacts/models/<run-id>` or `make evaluate-openset RUN_DIR=...`. Refit flat calibration only from the saved calibration partition with `make calibrate RUN_DIR=...`. `make train-baselines` runs separate architecture experiments on the same supplied split; these are full training runs and require suitable data and compute.

Flat and hierarchical checkpoints can be exported to parity-checked ONNX artifacts with:

```sh
uv run --group ml sar-platform export-model artifacts/models/<run-id>
MODEL_CONTRACT_PATH=artifacts/models/<run-id>/model-contract.json \
  cargo run --locked -p sar-platform-api
```

The Rust API accepts already-preprocessed normalized intensity arrays. It does not decode TIFF files or run SAR preprocessing. Its unauthenticated endpoints are intended for trusted local use; see the [API](docs/api.md), [inference](docs/inference.md), and [deployment](docs/deployment.md) guides.

## Research interface

Start the Next.js application with `pnpm dev` and open <http://localhost:3000>. It provides dataset, taxonomy, sample, recognition, experiment, hierarchical-comparison, open-set, feature-space, acquisition-condition, and methodology views. The recognition workspace selects and compares configured models on indexed preprocessed samples. Selecting an explorer card opens synchronized source-TIFF display and normalized-intensity views with zoom, pan, pixel inspection, histogram, display windowing, and colormaps. Sample inspection can also retrieve nearest samples from a selected embedding run by cosine similarity while excluding the same vessel group. These neighbors indicate model-space proximity, not verified vessel identity or physical similarity. Analyses use imported data and recorded experiment artifacts; empty states do not substitute fabricated observations. The UI reads local sanitized indexes and artifacts, not the original private metadata.

Additional commands produce embeddings, few-shot prototype reports, long-tail summaries, acquisition-condition analyses, explanations, inference-cost profiles, model cards, and multi-seed category benchmarks. See [research analysis workflows](docs/research-analysis.md) and [evaluation](docs/evaluation.md).

Use `--architecture sar_small_cnn` for the built-in single-channel CNN, or pass a timm architecture name such as `resnet18`, `efficientnet_b0`, `convnext_tiny`, or `vit_tiny_patch16_224`. For a non-neural comparison on the same group-disjoint split, run `make train-classical`. It uses fixed intensity and spatial-profile features with a standardized logistic-regression classifier; the output remains a software-generated baseline until trained on a licensed local dataset.

## Run services with Compose

```sh
docker compose config --quiet
docker compose build
docker compose up -d
```

The web app, Rust API, and MLflow server bind to host loopback ports 3000, 8080, and 5000. Data and model artifacts are mounted read-only in the application containers. See [deployment](docs/deployment.md) for model configuration and operational limits.

## Verification

```sh
make test
make lint
make build
make test-e2e-install
make test-e2e
```

The automated tests use small deterministic fixtures to check software behavior; fixture outputs are not scientific results. The browser suite checks application routes using an empty local-data root. CI does not download the research dataset or run a benchmark.

## Research scope and limitations

The platform currently supports connected vessel/duplicate group splits, but cannot perform verified scene-held-out evaluation because reliable scene identifiers are not present in the available metadata. Flat open-set training compares eight methods, including support-gated OpenMax; flat inference can deploy max-softmax, max-logit, entropy or energy rejection when that method has validation artifacts. Distance methods and OpenMax remain research-report methods. Hierarchical inference uses parent-conditioned subtype heads and calibrated hierarchical probabilities, with category-only output below a configured child-confidence threshold. The category benchmark reports seed and vessel-group bootstrap intervals and can add a hardware-matched accuracy/latency Pareto comparison from saved profiles. A model-promotion registry and several planned visualizations remain; real-data embeddings, explanations, condition summaries, and model metrics require a locally obtained dataset and adequate compute.

SAR-AIS labels may be incorrect, image chips may contain contextual objects, category support may be sparse, and acquisition conditions may be confounded. FUSAR-Ship does not establish cross-satellite generalization. Unknown rejection indicates a mismatch with known training classes; it does not identify an unseen vessel. The platform is for historical scientific research, not operational maritime tracking or targeting. See [limitations](docs/limitations.md) and the methodology view in the research interface.

## Documentation

- [Architecture](docs/architecture.md)
- [Dataset and licensing notes](docs/dataset.md)
- [Taxonomy inventory](docs/taxonomy.md)
- [Preprocessing](docs/preprocessing.md)
- [Split protocols](docs/split-protocols.md)
- [Training](docs/training.md)
- [Hierarchical classification](docs/hierarchical-classification.md)
- [Open-set recognition](docs/open-set-recognition.md)
- [Calibration](docs/calibration.md)
- [Evaluation](docs/evaluation.md)
- [Research analyses](docs/research-analysis.md)
- [Inference and API](docs/inference.md) · [API reference](docs/api.md)
- [OpenAPI contract](openapi.json)
- [Reproducibility](docs/reproducibility.md)
- [Deployment](docs/deployment.md)
- [Limitations](docs/limitations.md)
- [Contributing](CONTRIBUTING.md) · [Security](.github/SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md)
- [Citation metadata](CITATION.cff) · [License](LICENSE) · [Third-party materials notice](NOTICE)

To create a local metadata-only review bundle from a completed run, use `make publish-artifacts RUN_DIR=artifacts/models/<run-id>`. It excludes weights, prediction arrays, images, and dataset files; review dataset and artifact rights before any external redistribution.

## License & Custom Work

[![Hire me](https://img.shields.io/badge/Open%20to%20work-work%40withrana.com-brightgreen)](mailto:work@withrana.com) [![LinkedIn](https://img.shields.io/badge/LinkedIn-workwithrana-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/workwithrana)
[![Upwork](https://img.shields.io/badge/Upwork-Hire%20Me-14A800?style=flat&logo=upwork&logoColor=white)](https://www.upwork.com/freelancers/~01bbcf6edb91a8df5f)
[![Contra](https://img.shields.io/badge/Contra-Hire%20Me-000000?style=flat)](https://contra.com/ranajahanzaib/)

**License:** MIT, see [LICENSE](LICENSE). Free for personal, academic, and commercial use.

**Author:** Rana Jahanzaib

**Need this built for your stack?** Email me what you're working on: work@withrana.com

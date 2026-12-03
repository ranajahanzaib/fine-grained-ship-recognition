# Research analysis workflows

These analyses consume recorded checkpoints, predictions, and sample manifests. They do not fabricate fallback observations. Where a required cohort or provenance field is missing, the report records an unavailable reason.

## Feature embeddings

After training a flat classifier, extract its pre-logit representation for the split samples:

```sh
uv run --group ml sar-platform embeddings artifacts/models/<run-id> \
  --manifest data/manifests/samples.parquet \
  --split-manifest data/splits/connected-vessel-duplicate-v2-seed-42.parquet \
  --processed-dir data/processed/fusar-v1 \
  --projection pca --projection umap --projection tsne --tsne-max-samples 5000
```

The available projections are PCA, UMAP and t-SNE. PCA and UMAP fit on training embeddings and transform validation, calibration and test embeddings. t-SNE is an exploratory visualization fitted on all displayed samples or on a deterministic random subset limited by `--tsne-max-samples`; its all-data fit scope and omitted sample count are recorded. The atlas lets users switch projections and reports the fitting scope. `artifacts/embeddings/<run-id>/embeddings.npz` stores sample IDs, class IDs, split names, pseudonymous group IDs, full embeddings and each selected projection. The JSON sidecar records model, split, manifest fingerprints and projection parameters. Nonlinear projections are stochastic/exploratory; 2D neighborhoods and distances are not physical vessel similarity or evaluation metrics.

## Few-shot prototype episodes

```sh
uv run --group ml sar-platform evaluate-few-shot \
  artifacts/embeddings/<run-id>/embeddings.npz \
  --n-way 5 --k-shot 1 --episodes 500 --metric cosine
```

Only classes with train support and test query groups are eligible. A known vessel group cannot appear in both partitions. Each episode draws its K support examples from distinct training vessel groups and queries a distinct test group. The report includes eligible classes, episode macro accuracy and an episode-bootstrap interval; the interval is conditional on this dataset and does not replace group-aware resampling of a new dataset.

## Long-tail support tiers

```sh
uv run --group ml sar-platform analyze-long-tail artifacts/models/<run-id>
```

The report groups eligible flat test classes into empirical tertiles based on distinct training vessel-group support and summarizes per-class held-out F1. Tiers may be empty when the support distribution has ties; no classes are reassigned to make the groups look balanced.

## Acquisition conditions

```sh
uv run --group ml sar-platform analyze-conditions \
  --manifest data/manifests/samples.parquet \
  artifacts/models/<run-id> \
  --processed-dir data/processed/fusar-v1 --bins 4
```

The analysis joins held-out predictions by sample ID and groups accuracy by observed polarization, scene-center look angle and reported vessel dimensions. Optional processed arrays add normalized-intensity summaries. Confidence intervals resample vessel groups; records without a verified vessel group use sample-level units and are identified in the report. Look angle is only a scene-level approximation. Source height/width spacing is not mapped to range/azimuth because that relationship is unverified; those condition analyses are reported unavailable. These are descriptive associations, not causal estimates.

## Explanations

```sh
uv run --group ml sar-platform explain artifacts/models/<run-id> <sample-id> \
  --processed-dir data/processed/fusar-v1 \
  --method integrated_gradients
```

Supported methods are integrated gradients, occlusion sensitivity, Grad-CAM, and Grad-CAM++ for models with a spatial convolutional feature map. Both CAM methods use the final convolutional layer; transformer token attribution is not supported. Grad-CAM++ uses positive-gradient alpha weighting from the [original method](https://arxiv.org/abs/1710.11063). Its implementation has deterministic convolutional smoke coverage, but has not been validated across architectures or on a real FUSAR-Ship benchmark. The default target is the model's predicted class; `--target-class-id` requests a supported class explicitly. The `.npz` result contains the normalized input and same-sized attribution map; the JSON sidecar identifies the sample, reference label when available, prediction, target, method, selected CAM layer when applicable, and checkpoint digest. The CLI also writes a display-only PNG overlay with positive attribution in red and negative attribution in blue. After generating an explanation for a recognition run, the recognition workspace displays matching sample/model overlays. Attribution maps are not segmentation masks and do not prove a causal explanation. The integrated-gradients zero baseline is the low end of the normalized-intensity representation, not calibrated SAR background.

Profile inference cost on real held-out test chips with `uv run --group ml sar-platform profile-model artifacts/models/<run-id> --processed-dir data/processed/fusar-v1 --batch-size 1`. The command records checkpoint size, parameter count, input shape, device, warm-up count, timed iterations, latency distribution, throughput, and peak allocated CUDA memory when available. CPU and MPS peak memory are not measured. The report is hardware- and runtime-specific and contains no accuracy claim.

All command outputs depend on locally imported data and real trained runs. A run that lacks enough independent vessels, classes, metadata, or predictions fails with a clear error or writes an unavailable reason rather than inventing results.

## Similar-sample retrieval

Embedding extraction retains the full feature matrix and a server-side pseudonymous vessel-group index. The sample inspection page can retrieve the eight nearest samples by cosine similarity from a selected embedding run, excluding the query vessel group. The API returns sample IDs and scores without returning group identifiers. This is an exploratory model-space lookup; it does not establish physical similarity, identity, or taxonomy. It requires a locally generated embedding artifact with the retrieval sidecars.

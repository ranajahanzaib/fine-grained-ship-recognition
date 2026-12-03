# Split protocols

The ordinary `split` command creates immutable connected components using exact image checksums and pseudonymous vessel IDs. A component is assigned as a unit to train, validation, calibration or test. Ship samples with no verified vessel identity and no link to a non-ship component remain unassigned. Assignment is deterministic by seed and currently is not class-stratified. Source scenes are not inferred, so scene-held-out evaluation is unavailable.

Run `uv run sar-platform audit-duplicates --manifest data/manifests/samples.parquet --source data/raw` to generate `data/manifests/near-duplicate-candidates.csv`. This review aid computes a 64-bit difference hash after per-chip 1st–99th percentile display scaling. It supports single-band 2D TIFFs; unsupported files are counted as skipped. The default Hamming-distance threshold is six bits and can be changed with `--threshold`. Output is capped at 1,000,000 candidate pairs by default; a cap failure removes the partial output and asks for a stricter threshold or an explicitly reviewed higher cap. Similarity is not proof of a duplicate, so the CSV leaves `verified` blank and must be reviewed against the source imagery. To prevent a confirmed pair crossing partitions, mark its row `verified=true` and pass the file to the split command:

```sh
uv run sar-platform split \
  --manifest data/manifests/samples.parquet \
  --verified-near-duplicates data/manifests/near-duplicate-candidates.csv \
  --seed 42
```

Only explicitly verified pairs are joined. The split report records the reviewed file fingerprint and number of joined pairs; unverified candidates do not change assignments.

For a conventional comparison only, `split-random` creates a class-stratified sample-level split:

```sh
uv run sar-platform split-random --manifest data/manifests/samples.parquet --seed 42
```

This baseline deliberately allows vessels and exact duplicates to cross partitions. Its report counts observed identity and checksum overlap and sets `group_disjoint` to false. Training accepts the protocol but adds a leakage warning to the experiment report. Use the connected-group split for primary evaluation. Strata with fewer than four samples are pooled for allocation, so their per-partition class coverage is not guaranteed.

The flat open-set protocol is generated separately:

```sh
uv run sar-platform split-open-set \
  --unknown-validation-category 14 \
  --unknown-test-category 15 \
  --seed 42
```

Each complete unknown primary category is isolated into validation or test; the validation and test unknown categories are disjoint. Known vessel/duplicate groups are assigned to known train, validation, calibration and test partitions. Collisions between withheld unknown classes and known groups fail validation rather than silently leaking. Train with `--label category_id` to select the corresponding protocol. The validation unknown groups select thresholds; the unknown test groups are reserved for evaluation.

Every split JSON records a manifest fingerprint and assignment counts. Training verifies the split fingerprint, group separation and protocol partitions before loading images. Do not edit an existing split artifact; use a new seed or protocol version. Scene-held-out splits remain unavailable until verified scene identifiers are present in the source metadata.

After creating any supported split, the command writes a sample-ID-only lookup to `data/manifests/samples.public-splits.json` and an immutable sidecar beside the split artifact. The active lookup records the most recently generated protocol and its dataset and split fingerprints. The sample explorer can filter by its partitions, and sample details display the assigned partition and protocol. It excludes vessel-group IDs, image checksums, source paths and raw metadata.

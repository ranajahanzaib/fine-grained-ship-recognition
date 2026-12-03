.PHONY: setup data-fetch data-import data-validate taxonomy audit-duplicates split split-reviewed split-random split-open-set preprocess train-smoke train-baselines train-hierarchical train-classical export-model export-models evaluate evaluate-openset calibrate model-card embeddings evaluate-few-shot analyze-long-tail analyze-conditions benchmark-runs explain publish-artifacts research dev build lint test compose-config compose-build compose-up compose-down
setup:
	uv sync --locked --all-groups
	pnpm install --frozen-lockfile
	cargo build --workspace --locked

data-fetch:
	uv run sar-platform data-fetch

data-import:
	uv run sar-platform import-archive $(ARCHIVE) --destination data/raw

data-validate:
	uv run sar-platform ingest --source data/raw

taxonomy:
	uv run sar-platform taxonomy --manifest data/manifests/samples.parquet

audit-duplicates:
	uv run sar-platform audit-duplicates --manifest data/manifests/samples.parquet --source data/raw

split:
	uv run sar-platform split --manifest data/manifests/samples.parquet --seed $(or $(SEED),42)

split-reviewed:
	@test -n "$(VERIFIED_DUPLICATES)" || (echo "Set VERIFIED_DUPLICATES to the reviewed candidate CSV" >&2; exit 2)
	uv run sar-platform split --manifest data/manifests/samples.parquet --verified-near-duplicates $(VERIFIED_DUPLICATES) --seed $(or $(SEED),42)

split-random:
	uv run sar-platform split-random --manifest data/manifests/samples.parquet --seed $(or $(SEED),42)

split-open-set:
	uv run sar-platform split-open-set --manifest data/manifests/samples.parquet --unknown-validation-category $(UNKNOWN_VALIDATION_CATEGORY) --unknown-test-category $(UNKNOWN_TEST_CATEGORY) --seed $(or $(SEED),42)

preprocess:
	uv run sar-platform preprocess --source data/raw --manifest data/manifests/samples.parquet

train-smoke:
	uv run --group ml sar-platform train --architecture sar_small_cnn --input-size 64 --epochs 2 --batch-size 4 --patience 1 --min-class-support 2 --device auto

train-hierarchical:
	uv run --group ml sar-platform train-hierarchical --architecture resnet18 --input-size 64 --epochs 2 --batch-size 4 --patience 1 --min-class-support 2 --device auto

train-classical:
	uv run --group ml sar-platform train-classical --manifest $(or $(MANIFEST),data/manifests/samples.parquet) --split-manifest $(or $(SPLIT_MANIFEST),data/splits/connected-vessel-duplicate-v2-seed-42.parquet) --processed-dir $(or $(PROCESSED_DIR),data/processed/fusar-v1) --label $(or $(LABEL),category_id) --seed $(or $(SEED),42)

train-baselines:
	@for architecture in $(or $(ARCHITECTURES),resnet18 efficientnet_b0 convnext_tiny vit_tiny_patch16_224); do \
		uv run --group ml sar-platform train --manifest $(or $(MANIFEST),data/manifests/samples.parquet) --split-manifest $(or $(SPLIT_MANIFEST),data/splits/connected-vessel-duplicate-v2-seed-42.parquet) --processed-dir $(or $(PROCESSED_DIR),data/processed/fusar-v1) --architecture $$architecture --device $(or $(DEVICE),auto) || exit $$?; \
	done

export-model:
	uv run --group ml sar-platform export-model $(RUN_DIR)

export-models:
	uv run --group ml sar-platform export-model $(RUN_DIR)

evaluate:
	uv run sar-platform evaluate $(RUN_DIR)

evaluate-openset:
	uv run sar-platform evaluate-openset $(RUN_DIR)

calibrate:
	uv run --group ml sar-platform calibrate $(RUN_DIR)

model-card:
	uv run --group ml sar-platform model-card $(RUN_DIR)

embeddings:
	uv run --group ml sar-platform embeddings $(RUN_DIR) --manifest $(or $(MANIFEST),data/manifests/samples.parquet) --split-manifest $(or $(SPLIT_MANIFEST),data/splits/connected-vessel-duplicate-v2-seed-42.parquet) --processed-dir $(or $(PROCESSED_DIR),data/processed/fusar-v1) $(foreach projection,$(or $(PROJECTIONS),pca),--projection $(projection)) --tsne-max-samples $(or $(TSNE_MAX_SAMPLES),5000)

evaluate-few-shot:
	uv run --group ml sar-platform evaluate-few-shot $(EMBEDDINGS) --n-way $(or $(N_WAY),5) --k-shot $(or $(K_SHOT),1) --episodes $(or $(EPISODES),500)

analyze-long-tail:
	uv run --group ml sar-platform analyze-long-tail $(RUN_DIR)

analyze-conditions:
	uv run --group ml sar-platform analyze-conditions --manifest $(or $(MANIFEST),data/manifests/samples.parquet) $(RUN_DIR)

benchmark-runs:
	@test -n "$(RUN_DIRS)" || (echo "Set RUN_DIRS to at least two compatible experiment directories" >&2; exit 2)
	uv run --group ml sar-platform benchmark-runs $(RUN_DIRS) --manifest $(or $(MANIFEST),data/manifests/samples.parquet) --output $(or $(OUTPUT),artifacts/reports/model-benchmark.json) --bootstrap-replicates $(or $(BOOTSTRAP_REPLICATES),2000) --seed $(or $(SEED),42)

explain:
	uv run --group ml sar-platform explain $(RUN_DIR) $(SAMPLE_ID) --processed-dir $(or $(PROCESSED_DIR),data/processed/fusar-v1)

publish-artifacts:
	uv run sar-platform publish-artifacts $(RUN_DIR)

research:
	uv run sar-platform research

dev:
	pnpm dev

build:
	pnpm --dir apps/web build
	cargo build --workspace --locked

lint:
	pnpm lint
	cargo fmt --all -- --check

test:
	uv run --group dev --group ml pytest
	cargo test --workspace --locked
	pnpm --dir apps/web test:unit

compose-config:
	docker compose config --quiet

test-e2e:
	pnpm --dir apps/web test:e2e

test-e2e-install:
	pnpm --dir apps/web exec playwright install chromium

compose-build:
	docker compose build

compose-up:
	docker compose up -d

compose-down:
	docker compose down

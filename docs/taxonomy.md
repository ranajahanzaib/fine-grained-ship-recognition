# Taxonomy inventory

Run `uv run sar-platform taxonomy --manifest data/manifests/samples.parquet` after ingestion. The inventory records only category and subcategory codes observed in the local sample manifest, observed support, distinct pseudonymous vessel support, and metadata-derived names when a mapping is unambiguous. It preserves unknown names and conflicts instead of filling them from the published headline taxonomy.

The current source taxonomy is inferred from the documented `Ship_CxxSyyNzzzz` filename codes. Category names come from a metadata `path` value only when present and unambiguous. The inventory distinguishes observed classes from training-eligible classes. It does not claim all 15/98 published category labels are present in a local release. See [dataset ingestion](dataset.md) for data provenance and [hierarchical classification](hierarchical-classification.md) for model mapping.

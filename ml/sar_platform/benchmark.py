"""Strict, artifact-backed multi-seed model benchmark summaries."""
from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_profile(run_dir: Path, run_id: str, sample_ids: np.ndarray) -> dict[str, Any] | None:
    """Read an optional profile only when it belongs to this exact checkpoint."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", run_id) or run_id in {".", ".."}:
        raise ValueError(f"Invalid experiment run ID: {run_id!r}")
    profile_path = Path("artifacts/reports/profiling") / f"{run_id}.json"
    if not profile_path.is_file():
        return None
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "model.pt"
    if profile.get("run_id") != run_id or not checkpoint_path.is_file() or profile.get("checkpoint_sha256") != _sha256(checkpoint_path):
        raise ValueError(f"{profile_path} does not match the run's current checkpoint")
    profiled_ids = profile.get("sample_ids")
    if not isinstance(profiled_ids, list) or not profiled_ids or not set(map(str, profiled_ids)).issubset(set(sample_ids.tolist())):
        raise ValueError(f"{profile_path} must reference scored held-out test samples from this benchmark")
    latency = profile.get("latency_seconds", {})
    throughput = profile.get("throughput_samples_per_second")
    input_shape = profile.get("input_shape_nchw")
    if not isinstance(latency, dict) or not isinstance(input_shape, list) or len(input_shape) != 4:
        raise ValueError(f"{profile_path} is missing valid latency or input-shape metadata")
    if not all(isinstance(latency.get(key), (int, float)) and np.isfinite(latency[key]) and latency[key] > 0 for key in ("mean", "median", "p95")):
        raise ValueError(f"{profile_path} has invalid latency values")
    if not isinstance(throughput, (int, float)) or not np.isfinite(throughput) or throughput <= 0:
        raise ValueError(f"{profile_path} has invalid throughput")
    return profile


def _load_category_predictions(run_dir: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, str, np.ndarray]:
    report_path = run_dir / "metrics.json"
    predictions_path = run_dir / "test_predictions.npz"
    if not report_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError(f"{run_dir} must contain metrics.json and test_predictions.npz")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    with np.load(predictions_path, allow_pickle=False) as artifact:
        sample_ids = np.asarray(artifact["sample_ids"]).astype(str)
        if report.get("task") == "hierarchical-object-category-subcategory-classification":
            indices = np.asarray(artifact["category_targets"], dtype=np.int64)
            predicted_indices = np.asarray(artifact["taxonomy_decoded_category"], dtype=np.int64)
            classes = np.asarray(artifact["category_ids"], dtype=np.int64)
            target_name = "category_id"
        else:
            target_name = str(report.get("label_field", ""))
            if target_name != "category_id":
                raise ValueError(f"{run_dir.name} is not a primary-category classification run")
            indices = np.asarray(artifact["targets"], dtype=np.int64)
            predicted_indices = np.asarray(artifact["predictions"], dtype=np.int64)
            classes = np.asarray(artifact["class_ids"], dtype=np.int64)
        if indices.shape != sample_ids.shape or predicted_indices.shape != sample_ids.shape:
            raise ValueError(f"{run_dir.name} prediction arrays do not align with sample IDs")
        eligible = (indices >= 0) & (indices < classes.size) & (predicted_indices >= 0) & (predicted_indices < classes.size)
        ids = sample_ids[eligible]
        targets = classes[indices[eligible]]
        predictions = classes[predicted_indices[eligible]]
    if not ids.size or len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{run_dir.name} has no scored samples or duplicate sample IDs")
    return report, ids, targets, predictions, target_name, np.sort(classes)


def benchmark_runs(
    run_dirs: list[Path],
    manifest: Path,
    output: Path,
    *,
    bootstrap_replicates: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize compatible category predictions with seed/group uncertainty.

    Each configuration is summarized independently. Bootstrap replicates draw
    model seeds and vessel groups with replacement. Unknown vessel identities
    fall back to sample-level units and are counted in the output.
    """
    if len(run_dirs) < 2:
        raise ValueError("At least two run directories are required")
    if bootstrap_replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    loaded = [_load_category_predictions(Path(path)) for path in run_dirs]
    run_ids = [str(item[0].get("run_id", Path(path).name)) for item, path in zip(loaded, run_dirs)]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Run IDs must be unique")
    reference, sample_ids, targets, _, reference_label, reference_classes = loaded[0]
    reference_provenance = reference.get("provenance", {})
    split_fingerprint = reference_provenance.get("split_manifest_sha256")
    dataset_fingerprint = reference_provenance.get("sample_manifest_sha256")
    if not split_fingerprint or not dataset_fingerprint:
        raise ValueError("Every run must record dataset and split fingerprints")
    if _sha256(manifest) != dataset_fingerprint:
        raise ValueError("The supplied dataset manifest does not match the recorded dataset fingerprint")
    for report, ids, run_targets, _, label_name, class_values in loaded:
        provenance = report.get("provenance", {})
        if provenance.get("split_manifest_sha256") != split_fingerprint or provenance.get("sample_manifest_sha256") != dataset_fingerprint:
            raise ValueError("Runs must use the same dataset and immutable split fingerprints")
        if not np.array_equal(ids, sample_ids) or not np.array_equal(run_targets, targets):
            raise ValueError("Runs must score the same ordered test samples and category labels")
        if label_name != reference_label or not np.array_equal(class_values, reference_classes):
            raise ValueError("Runs must use the same target field and complete eligible class space")
    manifest_rows = pl.read_parquet(manifest)
    if not {"sample_id", "vessel_group_id"}.issubset(manifest_rows.columns):
        raise ValueError("Manifest must contain sample_id and vessel_group_id")
    group_rows = manifest_rows.select("sample_id", "vessel_group_id").filter(pl.col("sample_id").is_in(sample_ids.tolist())).to_dicts()
    group_by_sample = {str(row["sample_id"]): (str(row["vessel_group_id"]) if row.get("vessel_group_id") else f"sample:{row['sample_id']}") for row in group_rows}
    missing = [sample_id for sample_id in sample_ids if sample_id not in group_by_sample]
    if missing:
        raise ValueError(f"Manifest is missing {len(missing)} scored test samples")
    sample_groups = np.asarray([group_by_sample[sample_id] for sample_id in sample_ids])
    fallback_samples = int(sum(group.startswith("sample:") for group in sample_groups))

    # A configuration key holds all controlled settings except the random seed.
    def configuration(report: dict[str, Any]) -> dict[str, Any]:
        return {
            "architecture": report.get("architecture") or report.get("classifier"),
            "task": report.get("task"),
            "label_field": "category_id",
            "input_size": report.get("input_size"),
            "pretrained": report.get("pretrained", False),
            "batch_size": report.get("batch_size"),
            "learning_rate": report.get("learning_rate"),
            "max_epochs": report.get("max_epochs", report.get("epochs_completed")),
            "parameter_count": report.get("parameter_count"),
            "feature_count": report.get("feature_count"),
            "optimizer": report.get("optimizer"),
            "training_options": report.get("training_options", {}),
            "device": report.get("device"),
        }

    configurations: dict[str, dict[str, Any]] = {}
    profile_by_run: dict[str, dict[str, Any] | None] = {}
    for index, (report, ids, _, predictions, _, _) in enumerate(loaded):
        config = configuration(report)
        key = json.dumps(config, sort_keys=True, separators=(",", ":"))
        group = configurations.setdefault(key, {"configuration": config, "runs": []})
        group["runs"].append({"run_id": run_ids[index], "seed": report.get("seed"), "predictions": predictions.tolist(), "sample_ids": ids.tolist()})
        profile_by_run[run_ids[index]] = _load_profile(Path(run_dirs[index]), run_ids[index], ids)

    rng = np.random.default_rng(seed)
    reports = []
    for group in configurations.values():
        runs = group["runs"]
        seeds = [run["seed"] for run in runs]
        if any(value is None for value in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Each configuration must have distinct, recorded random seeds")
        correct = np.asarray([np.asarray(run["predictions"]) == targets for run in runs], dtype=np.float64)
        run_accuracy = correct.mean(axis=1)
        independent_groups = np.unique(sample_groups)
        group_sample_indices = [np.flatnonzero(sample_groups == value) for value in independent_groups]
        intervals = None
        interval_reason = None
        if len(runs) < 2:
            interval_reason = "At least two independent model seeds are required for seed-and-group uncertainty."
        elif len(independent_groups) < 2:
            interval_reason = "At least two independent vessel or sample groups are required for bootstrap uncertainty."
        else:
            bootstrap = np.empty(bootstrap_replicates, dtype=np.float64)
            for iteration in range(bootstrap_replicates):
                chosen_runs = rng.integers(0, len(runs), size=len(runs))
                chosen_groups = rng.integers(0, len(group_sample_indices), size=len(group_sample_indices))
                indices = np.concatenate([group_sample_indices[value] for value in chosen_groups])
                bootstrap[iteration] = float(correct[chosen_runs][:, indices].mean())
            intervals = [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])]
        profiles = [profile_by_run[run["run_id"]] for run in runs]
        profile_complete = all(profile is not None for profile in profiles)
        profile_contexts = {
            json.dumps({"device": profile["device"], "device_name": profile["device_name"], "torch_version": profile["torch_version"], "input_shape_nchw": profile["input_shape_nchw"]}, sort_keys=True)
            for profile in profiles if profile is not None
        }
        efficiency = None
        if profile_complete and len(profile_contexts) == 1:
            concrete_profiles = [profile for profile in profiles if profile is not None]
            efficiency = {
                "device": concrete_profiles[0]["device"],
                "device_name": concrete_profiles[0]["device_name"],
                "input_shape_nchw": concrete_profiles[0]["input_shape_nchw"],
                "torch_version": concrete_profiles[0]["torch_version"],
                "profile_count": len(concrete_profiles),
                "median_latency_seconds_per_sample": float(np.mean([profile["latency_seconds"]["median"] / profile["input_shape_nchw"][0] for profile in concrete_profiles])),
                "p95_latency_seconds_per_sample": float(np.mean([profile["latency_seconds"]["p95"] / profile["input_shape_nchw"][0] for profile in concrete_profiles])),
                "mean_throughput_samples_per_second": float(np.mean([profile["throughput_samples_per_second"] for profile in concrete_profiles])),
                "mean_checkpoint_bytes": float(np.mean([profile["checkpoint_bytes"] for profile in concrete_profiles])),
            }
        reports.append({
            "configuration": group["configuration"],
            "run_count": len(runs),
            "seeds": sorted(int(value) for value in seeds),
            "run_ids": [run["run_id"] for run in runs],
            "seed_mean_accuracy": float(run_accuracy.mean()),
            "seed_standard_deviation": float(run_accuracy.std(ddof=1)) if len(runs) > 1 else None,
            "seed_and_group_bootstrap_accuracy_ci95": intervals,
            "interval_unavailable_reason": interval_reason,
            "test_sample_count": int(len(sample_ids)),
            "independent_group_count": int(len(independent_groups)),
            "mean_parameter_count": group["configuration"]["parameter_count"],
            "efficiency": efficiency,
            "efficiency_unavailable_reason": None if efficiency else ("Every seed needs a matching checkpoint profile on the same device, runtime, and input shape." if profile_complete else "Profile every run with profile-model before comparing efficiency."),
        })
    profiled = [item for item in reports if item["efficiency"] is not None]
    comparable_contexts = {json.dumps({"device": item["efficiency"]["device"], "device_name": item["efficiency"]["device_name"], "input_shape_nchw": item["efficiency"]["input_shape_nchw"], "torch_version": item["efficiency"]["torch_version"]}, sort_keys=True) for item in profiled}
    frontier = []
    if len(comparable_contexts) == 1:
        for candidate in profiled:
            cost = candidate["efficiency"]["median_latency_seconds_per_sample"]
            accuracy = candidate["seed_mean_accuracy"]
            dominated = any(
                other is not candidate
                and other["seed_mean_accuracy"] >= accuracy
                and other["efficiency"]["median_latency_seconds_per_sample"] <= cost
                and (other["seed_mean_accuracy"] > accuracy or other["efficiency"]["median_latency_seconds_per_sample"] < cost)
                for other in profiled
            )
            if not dominated:
                frontier.append(candidate["run_ids"])
    report = {
        "schema_version": "1.0.0",
        "protocol": "matched-category-test-seed-and-vessel-group-bootstrap-v1",
        "source": "recorded experiment prediction artifacts",
        "sample_manifest_sha256": dataset_fingerprint,
        "split_manifest_sha256": split_fingerprint,
        "bootstrap_unit": "model seed and vessel group; samples without verified vessel identity use sample-level units",
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "sample_count": int(len(sample_ids)),
        "independent_group_count": int(len(np.unique(sample_groups))),
        "samples_using_fallback_units": fallback_samples,
        "configurations": reports,
        "efficiency_pareto_frontier_run_groups": frontier,
        "efficiency_comparison_context": next(iter(comparable_contexts)) if len(comparable_contexts) == 1 else None,
        "limitations": ["Latency and throughput are hardware- and runtime-specific; only profiles with identical device, runtime, and input shape are compared.", "The efficiency frontier uses mean category accuracy and median latency per sample; uncertainty in accuracy is reported separately.", "Seed-and-group intervals are unavailable when a configuration has fewer than two model seeds or independent groups.", "The report does not establish scene-held-out or cross-satellite generalization."],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

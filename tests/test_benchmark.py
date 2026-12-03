import hashlib
import json

import numpy as np
import polars as pl
import pytest

from sar_platform.benchmark import benchmark_runs


def _write_run(root, run_id, seed, predictions, split_fingerprint="split-hash"):
    run = root / run_id
    run.mkdir()
    report = {
        "run_id": run_id,
        "task": "closed-set-flat-classification",
        "architecture": "sar_small_cnn",
        "label_field": "category_id",
        "seed": seed,
        "input_size": 32,
        "batch_size": 4,
        "learning_rate": 0.001,
        "max_epochs": 3,
        "parameter_count": 128,
        "provenance": {"sample_manifest_sha256": "data-hash", "split_manifest_sha256": split_fingerprint},
    }
    (run / "metrics.json").write_text(json.dumps(report))
    np.savez_compressed(
        run / "test_predictions.npz",
        sample_ids=np.asarray(["s1", "s2", "s3", "s4"]),
        targets=np.asarray([0, 1, 0, 1]),
        predictions=np.asarray(predictions),
        class_ids=np.asarray([10, 20]),
    )
    return run


def _bind_manifest(runs, manifest):
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for run in runs:
        report_path = run / "metrics.json"
        report = json.loads(report_path.read_text())
        report["provenance"]["sample_manifest_sha256"] = digest
        report_path.write_text(json.dumps(report))


def _write_profiles(runs, batch_size=1, latency=0.02):
    profile_root = runs[0].parent / "artifacts" / "reports" / "profiling"
    profile_root.mkdir(parents=True, exist_ok=True)
    for run in runs:
        checkpoint = run / "model.pt"
        checkpoint.write_bytes(b"checkpoint-" + run.name.encode())
        report = json.loads((run / "metrics.json").read_text())
        run_latency = latency * 2 if run.name.startswith("slow") else latency
        value = {
            "run_id": report["run_id"],
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "sample_ids": ["s1", "s2"],
            "latency_seconds": {"mean": run_latency, "median": run_latency, "p95": run_latency * 1.1},
            "throughput_samples_per_second": batch_size / run_latency,
            "input_shape_nchw": [batch_size, 1, 32, 32],
            "device": "cpu",
            "device_name": "test cpu",
            "torch_version": "test-runtime",
            "checkpoint_bytes": checkpoint.stat().st_size,
        }
        (profile_root / f"{report['run_id']}.json").write_text(json.dumps(value))


def test_benchmark_groups_seeds_and_vessels_from_recorded_predictions(tmp_path, monkeypatch):
    runs = [
        _write_run(tmp_path, "run-a", 1, [0, 1, 0, 0]),
        _write_run(tmp_path, "run-b", 2, [0, 1, 1, 1]),
    ]
    manifest = tmp_path / "manifest.parquet"
    pl.DataFrame({"sample_id": ["s1", "s2", "s3", "s4"], "vessel_group_id": ["v1", "v1", "v2", "v2"]}).write_parquet(manifest)
    _bind_manifest(runs, manifest)
    _write_profiles(runs)
    monkeypatch.chdir(tmp_path)
    report = benchmark_runs(runs, manifest, tmp_path / "benchmark.json", bootstrap_replicates=100, seed=7)
    config = report["configurations"][0]
    assert report["protocol"] == "matched-category-test-seed-and-vessel-group-bootstrap-v1"
    assert config["seeds"] == [1, 2]
    assert config["seed_mean_accuracy"] == pytest.approx(0.75)
    assert config["independent_group_count"] == 2
    assert config["seed_and_group_bootstrap_accuracy_ci95"] is not None
    assert report["samples_using_fallback_units"] == 0
    assert config["efficiency"]["median_latency_seconds_per_sample"] == pytest.approx(0.02)
    assert report["efficiency_pareto_frontier_run_groups"] == [["run-a", "run-b"]]
    assert json.loads((tmp_path / "benchmark.json").read_text())["source"] == "recorded experiment prediction artifacts"


def test_benchmark_rejects_runs_from_different_split_fingerprints(tmp_path):
    runs = [
        _write_run(tmp_path, "run-a", 1, [0, 1, 0, 0]),
        _write_run(tmp_path, "run-b", 2, [0, 1, 1, 1], split_fingerprint="other-split"),
    ]
    manifest = tmp_path / "manifest.parquet"
    pl.DataFrame({"sample_id": ["s1", "s2", "s3", "s4"], "vessel_group_id": ["v1", "v1", "v2", "v2"]}).write_parquet(manifest)
    _bind_manifest(runs, manifest)
    with pytest.raises(ValueError, match="same dataset and immutable split fingerprints"):
        benchmark_runs(runs, manifest, tmp_path / "benchmark.json", bootstrap_replicates=100)


def test_benchmark_rejects_profile_for_different_checkpoint(tmp_path, monkeypatch):
    runs = [_write_run(tmp_path, "run-a", 1, [0, 1, 0, 0]), _write_run(tmp_path, "run-b", 2, [0, 1, 1, 1])]
    manifest = tmp_path / "manifest.parquet"
    pl.DataFrame({"sample_id": ["s1", "s2", "s3", "s4"], "vessel_group_id": ["v1", "v1", "v2", "v2"]}).write_parquet(manifest)
    _bind_manifest(runs, manifest)
    _write_profiles(runs)
    monkeypatch.chdir(tmp_path)
    profile_path = tmp_path / "artifacts" / "reports" / "profiling" / "run-a.json"
    profile = json.loads(profile_path.read_text())
    profile["checkpoint_sha256"] = "stale-checkpoint"
    profile_path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="does not match the run's current checkpoint"):
        benchmark_runs(runs, manifest, tmp_path / "benchmark.json", bootstrap_replicates=100)


def test_pareto_frontier_retains_accuracy_latency_tradeoffs(tmp_path, monkeypatch):
    runs = [
        _write_run(tmp_path, "fast-a", 1, [0, 1, 0, 0]),
        _write_run(tmp_path, "fast-b", 2, [0, 1, 1, 1]),
        _write_run(tmp_path, "slow-a", 3, [0, 1, 0, 1]),
        _write_run(tmp_path, "slow-b", 4, [0, 1, 0, 1]),
    ]
    for run in runs[2:]:
        report_path = run / "metrics.json"
        report = json.loads(report_path.read_text())
        report["architecture"] = "resnet18"
        report_path.write_text(json.dumps(report))
    manifest = tmp_path / "manifest.parquet"
    pl.DataFrame({"sample_id": ["s1", "s2", "s3", "s4"], "vessel_group_id": ["v1", "v1", "v2", "v2"]}).write_parquet(manifest)
    _bind_manifest(runs, manifest)
    _write_profiles(runs)
    monkeypatch.chdir(tmp_path)
    report = benchmark_runs(runs, manifest, tmp_path / "benchmark.json", bootstrap_replicates=100)
    assert len(report["configurations"]) == 2
    assert report["efficiency_pareto_frontier_run_groups"] == [["fast-a", "fast-b"], ["slow-a", "slow-b"]]

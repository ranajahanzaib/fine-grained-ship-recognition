"""Train a conventional classifier on fixed SAR intensity and morphology features."""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .training import _sha256


def _image_features(image: np.ndarray) -> np.ndarray:
    """Return deterministic distribution, profile, and gradient features."""
    if image.ndim != 2 or min(image.shape) < 2 or not np.isfinite(image).all():
        raise ValueError("Expected finite 2D normalized intensity with both dimensions at least two pixels")
    if image.min() < 0 or image.max() > 1:
        raise ValueError("Normalized intensity must lie in [0, 1]")
    values = image.astype(np.float32, copy=False)
    quantiles = np.quantile(values, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    histogram = np.histogram(values, bins=24, range=(0, 1), density=False)[0].astype(np.float32)
    histogram /= max(float(histogram.sum()), 1.0)
    row_mean = np.asarray([part.mean() for part in np.array_split(values, 8, axis=0)])
    row_std = np.asarray([part.std() for part in np.array_split(values, 8, axis=0)])
    col_mean = np.asarray([part.mean() for part in np.array_split(values, 8, axis=1)])
    col_std = np.asarray([part.std() for part in np.array_split(values, 8, axis=1)])
    dy, dx = np.gradient(values)
    magnitude = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    orientation_hist = np.histogram(angle, bins=12, range=(-np.pi, np.pi), weights=magnitude)[0].astype(np.float32)
    orientation_hist /= max(float(orientation_hist.sum()), 1e-8)
    gradient_stats = np.asarray([magnitude.mean(), magnitude.std(), np.quantile(magnitude, 0.95)], dtype=np.float32)
    center_y, center_x = values.shape[0] // 2, values.shape[1] // 2
    radii = np.hypot(
        np.arange(values.shape[0])[:, None] - center_y,
        np.arange(values.shape[1])[None, :] - center_x,
    )
    radial = np.asarray([values[(radii >= lo) & (radii < hi)].mean() if np.any((radii >= lo) & (radii < hi)) else 0.0
                         for lo, hi in zip(np.linspace(0, radii.max() + 1e-6, 9)[:-1], np.linspace(0, radii.max() + 1e-6, 9)[1:])], dtype=np.float32)
    return np.concatenate((quantiles, histogram, row_mean, row_std, col_mean, col_std, orientation_hist, gradient_stats, radial)).astype(np.float32)


def train_classical_baseline(
    manifest: Path,
    split_manifest: Path,
    processed_dir: Path,
    output_root: Path,
    *,
    label: str = "category_id",
    min_class_support: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a train-only standardized logistic-regression baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if label not in {"category_id", "subcategory_id"}:
        raise ValueError("label must be category_id or subcategory_id")
    if min_class_support < 1:
        raise ValueError("min_class_support must be positive")
    for path in (manifest, split_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed arrays not found: {processed_dir}")
    split_report_path = split_manifest.with_suffix(".json")
    if not split_report_path.is_file():
        raise ValueError("Immutable split report is required beside the Parquet split manifest")
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    manifest_digest = _sha256(manifest)
    if split_report.get("manifest_sha256") != manifest_digest:
        raise ValueError("Split report fingerprint does not match the sample manifest")
    samples, splits = pl.read_parquet(manifest), pl.read_parquet(split_manifest)
    if not {"sample_id", "image_checksum", "vessel_group_id", label}.issubset(samples.columns):
        raise ValueError("Sample manifest is missing required classification or grouping columns")
    if not {"sample_id", "split_id"}.issubset(splits.columns):
        raise ValueError("Split manifest must contain sample_id and split_id")
    if samples["sample_id"].n_unique() != samples.height or splits["sample_id"].n_unique() != splits.height:
        raise ValueError("Sample and split manifests must have unique sample_id values")
    # The ingested canonical manifest includes a null split_id column. The
    # immutable split artifact is authoritative, so remove that placeholder
    # before joining to avoid Polars suffixing the real assignment column.
    if "split_id" in samples.columns:
        samples = samples.drop("split_id")
    joined = samples.join(splits.select("sample_id", "split_id"), on="sample_id", how="inner")
    if joined.height != splits.height or set(joined["split_id"].drop_nulls().unique().to_list()) != {"train", "validation", "calibration", "test"}:
        raise ValueError("Split manifest must join completely and contain train, validation, calibration, and test")
    random_baseline = split_report.get("protocol") == "random-stratified-v1"
    for group_key in ("vessel_group_id", "image_checksum"):
        if group_key not in joined.columns or random_baseline:
            continue
        leaks = joined.filter(pl.col(group_key).is_not_null()).group_by(group_key).agg(pl.col("split_id").n_unique().alias("n")).filter(pl.col("n") > 1)
        if leaks.height:
            raise ValueError(f"Split leakage detected across {group_key}")
    labelled = joined.filter(pl.col(label).is_not_null())
    support = labelled.filter(pl.col("split_id") == "train").group_by(label).agg(
        pl.len().alias("samples"), pl.col("vessel_group_id").drop_nulls().n_unique().alias("vessel_groups")
    )
    eligible = sorted(int(row[label]) for row in support.to_dicts() if row["samples"] >= min_class_support and row["vessel_groups"] >= min_class_support)
    if len(eligible) < 2:
        raise ValueError("Fewer than two labels meet training sample and independent-vessel support")
    class_to_index = {class_id: index for index, class_id in enumerate(eligible)}
    rows = labelled.filter(pl.col(label).is_in(eligible)).to_dicts()
    features: dict[str, np.ndarray] = {}
    for row in rows:
        path = processed_dir / f"{row['sample_id']}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing processed input: {path}")
        features[row["sample_id"]] = _image_features(np.load(path, allow_pickle=False))
    partitions = {part: [row for row in rows if row["split_id"] == part] for part in ("train", "validation", "calibration", "test")}
    if any(not partitions[part] for part in ("train", "validation", "test")):
        raise ValueError("Eligible classes left train, validation, or test without samples")
    x_train = np.stack([features[row["sample_id"]] for row in partitions["train"]])
    y_train = np.asarray([class_to_index[int(row[label])] for row in partitions["train"]])
    x_test = np.stack([features[row["sample_id"]] for row in partitions["test"]])
    y_test = np.asarray([class_to_index[int(row[label])] for row in partitions["test"]])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    model.fit(x_train, y_train)
    def decision_logits(matrix: np.ndarray) -> np.ndarray:
        scores = np.asarray(model.decision_function(matrix), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack((-scores / 2.0, scores / 2.0))
        return scores

    from .calibration import calibration_metrics, fit_temperature
    from scipy.special import softmax
    if partitions["calibration"]:
        x_calibration = np.stack([features[row["sample_id"]] for row in partitions["calibration"]])
        y_calibration = np.asarray([class_to_index[int(row[label])] for row in partitions["calibration"]])
        calibration_logits = decision_logits(x_calibration)
    else:
        y_calibration = np.empty((0,), dtype=np.int64)
        calibration_logits = np.empty((0, len(eligible)), dtype=np.float64)
    if np.unique(y_calibration).size >= 2:
        temperature, calibration_fit = fit_temperature(calibration_logits, y_calibration)
        calibration_report = calibration_metrics(calibration_logits, y_calibration, temperature=temperature)
    else:
        temperature = 1.0
        calibration_fit = {"status": "unavailable", "reason": "calibration partition has fewer than two eligible classes", "samples": int(y_calibration.size)}
        calibration_report = None
    test_logits = decision_logits(x_test)
    probabilities = softmax(test_logits / temperature, axis=1)
    predictions = probabilities.argmax(axis=1)
    precision, recall, class_f1, counts = precision_recall_fscore_support(y_test, predictions, labels=list(range(len(eligible))), zero_division=0)
    test_metrics = {
        "sample_count": len(y_test), "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y_test, predictions)),
        "top_2_accuracy": float(np.mean(np.any(np.argsort(test_logits, axis=1)[:, -min(2, len(eligible)):] == y_test[:, None], axis=1))),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=list(range(len(eligible)))).tolist(),
        "per_class": [{"class_id": eligible[index], "precision": float(precision[index]), "recall": float(recall[index]), "f1": float(class_f1[index]), "support": int(counts[index])} for index in range(len(eligible))],
    }
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-classical-{secrets.token_hex(3)}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    import joblib
    joblib.dump(model, run_dir / "model.joblib")
    np.savez_compressed(run_dir / "test_predictions.npz", sample_ids=np.asarray([row["sample_id"] for row in partitions["test"]]), targets=y_test, predictions=predictions, logits=test_logits, probabilities=probabilities, class_ids=np.asarray(eligible))
    report = {
        "artifact_schema": "sar-vessel-experiment-v1", "run_id": run_id, "dataset_version": "FUSAR-Ship-1.0",
        "split_protocol": split_report.get("protocol"), "split_seed": split_report.get("seed"),
        "task": "classical-feature-classification", "label_field": label, "architecture": "statistical-morphology-logistic-regression", "model_artifact": "model.joblib", "input_description": "Preprocessed normalized intensity summarized as quantile, histogram, spatial-profile, gradient, and radial features.",
        "feature_count": int(x_train.shape[1]), "feature_groups": ["intensity quantiles and histogram", "row and column intensity profiles", "gradient orientation and magnitude", "radial intensity profile"],
        "classifier": "StandardScaler + class-weighted LogisticRegression", "seed": seed,
        "class_ids": eligible, "training_support_by_class": {str(int(row[label])): {"samples": row["samples"], "vessel_groups": row["vessel_groups"]} for row in support.to_dicts() if int(row[label]) in eligible},
        "partition_samples": {part: len(items) for part, items in partitions.items()}, "metrics": {"calibration": {"fit": calibration_fit, "temperature": float(temperature), "calibrated": calibration_report}, "test": test_metrics, "test_calibrated": calibration_metrics(test_logits, y_test, temperature=temperature)},
        "provenance": {"sample_manifest_sha256": manifest_digest, "split_manifest_sha256": _sha256(split_manifest), "split_report_sha256": _sha256(split_report_path)},
        "limitations": ["Features summarize normalized chip intensity and simple spatial profiles; they are not calibrated SAR observables.", "The baseline is a conventional classifier comparison and does not use learned deep features.", "Test samples are used only for final evaluation."],
    }
    if random_baseline:
        report["limitations"].append("This sample-level random split permits vessel and exact duplicate leakage across partitions.")
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///./mlflow.db")
    mlflow.set_experiment("SAR Vessel Recognition")
    with mlflow.start_run(run_name=run_id) as active:
        mlflow.log_params({"classifier": report["classifier"], "label_field": label, "seed": seed, "feature_count": x_train.shape[1], "sample_manifest_sha256": manifest_digest, "split_manifest_sha256": report["provenance"]["split_manifest_sha256"]})
        mlflow.log_metrics({f"test.{key}": value for key, value in test_metrics.items() if isinstance(value, (int, float))})
        mlflow.log_metrics({f"test_calibrated.{key}": float(value) for key, value in report["metrics"]["test_calibrated"].items() if isinstance(value, (int, float))})
        mlflow.log_metric("calibration.temperature", float(temperature))
        mlflow.set_tags({"task": report["task"], "dataset_version": "FUSAR-Ship-1.0", "split_protocol": str(report["split_protocol"])})
        report["tracking"] = {"provider": "MLflow", "run_id": active.info.run_id, "status": "FINISHED"}
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(run_dir / "metrics.json"), artifact_path="reports")
        mlflow.log_artifact(str(run_dir / "model.joblib"), artifact_path="models")
        mlflow.log_artifact(str(run_dir / "test_predictions.npz"), artifact_path="predictions")
    return report

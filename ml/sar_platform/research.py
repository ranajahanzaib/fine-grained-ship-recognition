from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def project_embeddings(
    embeddings: np.ndarray,
    train_mask: np.ndarray,
    projections: tuple[str, ...] = ("pca",),
    *,
    tsne_max_samples: int = 5000,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Create projections while keeping their fitting populations explicit."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=bool)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all() or len(train_mask) != len(embeddings):
        raise ValueError("embeddings and training mask must be aligned finite arrays")
    if tsne_max_samples < 3:
        raise ValueError("t-SNE sample cap must be at least three")
    if not projections or set(projections) - {"pca", "umap", "tsne"} or len(set(projections)) != len(projections):
        raise ValueError("projections must be a unique non-empty selection from pca, umap, and tsne")
    coordinates = {method: np.full((len(embeddings), 2), np.nan, dtype=np.float32) for method in projections}
    metadata: dict[str, dict[str, Any]] = {}
    train_count = int(train_mask.sum())
    if "pca" in projections:
        if train_count < 2:
            metadata["pca"] = {"status": "unavailable", "reason": "fewer than two training embeddings"}
        else:
            from sklearn.decomposition import PCA

            reducer = PCA(n_components=2, svd_solver="full")
            reducer.fit(embeddings[train_mask])
            coordinates["pca"] = reducer.transform(embeddings).astype(np.float32)
            metadata["pca"] = {"status": "available", "fit_scope": "train_only", "fit_sample_count": train_count}
    if "umap" in projections:
        if train_count < 3:
            metadata["umap"] = {"status": "unavailable", "reason": "fewer than three training embeddings"}
        else:
            import umap

            reducer = umap.UMAP(n_components=2, n_neighbors=min(15, train_count - 1), min_dist=0.1, metric="cosine", random_state=seed, n_jobs=1, compatibility_layout=False)
            coordinates["umap"][train_mask] = reducer.fit_transform(embeddings[train_mask]).astype(np.float32)
            held_out_mask = ~train_mask
            if held_out_mask.any():
                coordinates["umap"][held_out_mask] = reducer.transform(embeddings[held_out_mask]).astype(np.float32)
            metadata["umap"] = {"status": "available", "fit_scope": "train_only", "fit_sample_count": train_count, "transform_sample_count": int(held_out_mask.sum()), "metric": "cosine", "n_neighbors": int(reducer.n_neighbors), "min_dist": float(reducer.min_dist), "random_seed": seed}
    if "tsne" in projections:
        from sklearn.manifold import TSNE

        sample_count = min(len(embeddings), tsne_max_samples)
        if sample_count < 3:
            metadata["tsne"] = {"status": "unavailable", "reason": "fewer than three embeddings"}
        else:
            selected_indices = np.sort(np.random.default_rng(seed).choice(len(embeddings), size=sample_count, replace=False))
            perplexity = max(1.0, min(30.0, (sample_count - 1) / 3.0))
            reducer = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", max_iter=1000, random_state=seed, method="barnes_hut")
            coordinates["tsne"][selected_indices] = reducer.fit_transform(embeddings[selected_indices]).astype(np.float32)
            metadata["tsne"] = {"status": "available", "fit_scope": "all_displayed_samples" if sample_count == len(embeddings) else "random_subset_of_all_displayed_samples", "fit_sample_count": int(sample_count), "excluded_sample_count": int(len(embeddings) - sample_count), "perplexity": perplexity, "random_seed": seed}
    return coordinates, metadata


def profile_model(
    run_dir: Path,
    processed_dir: Path,
    output_path: Path,
    *,
    sample_count: int = 32,
    batch_size: int = 1,
    warmup: int = 10,
    iterations: int = 50,
    device: str = "auto",
) -> dict[str, Any]:
    """Measure inference cost on real held-out normalized SAR inputs."""
    import platform
    import time

    import torch
    import torch.nn.functional as F

    from .training import _device_for

    run_dir, processed_dir, output_path = map(Path, (run_dir, processed_dir, output_path))
    if sample_count < 1 or batch_size < 1 or warmup < 0 or iterations < 1:
        raise ValueError("sample_count and batch_size must be positive; warmup non-negative; iterations positive")
    report_path, checkpoint_path = run_dir / "metrics.json", run_dir / "model.pt"
    predictions_path = run_dir / "test_predictions.npz"
    if not report_path.is_file() or not checkpoint_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError("Run directory must contain metrics.json, model.pt, and test_predictions.npz")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    with np.load(predictions_path, allow_pickle=False) as predictions:
        sample_ids = [str(value) for value in predictions["sample_ids"]]
    if sample_count > len(sample_ids):
        raise ValueError(f"Requested {sample_count} samples but the held-out test artifact has {len(sample_ids)}")
    if batch_size > sample_count:
        raise ValueError("batch_size cannot exceed sample_count")
    side = int(checkpoint["input_size"])
    arrays = []
    for sample_id in sample_ids[:sample_count]:
        path = processed_dir / f"{sample_id}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Processed held-out sample is missing: {sample_id}")
        image = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if image.ndim != 2 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"Expected finite normalized intensity values in [0,1] for {sample_id}")
        value = torch.from_numpy(image.copy())[None, None]
        if value.shape[-2:] != (side, side):
            value = F.interpolate(value, size=(side, side), mode="bilinear", align_corners=False)
        arrays.append(value)
    device_value = _device_for(torch, device)
    if report.get("task") == "hierarchical-object-category-subcategory-classification":
        from .models import create_hierarchical_model

        model = create_hierarchical_model(
            checkpoint["architecture"],
            category_count=len(checkpoint["category_ids"]),
            subcategory_count=len(checkpoint["subcategory_ids"]),
            pretrained=False,
            parent_indices=checkpoint.get("parent_indices") if checkpoint.get("hierarchical_head") == "parent-conditioned-v1" else None,
            parent_conditioned=checkpoint.get("hierarchical_head") == "parent-conditioned-v1",
        )
    else:
        from .models import create_flat_model

        model = create_flat_model(checkpoint["architecture"], num_classes=len(checkpoint["class_ids"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval().to(device_value)
    batch = torch.cat(arrays[:batch_size], dim=0).to(device_value)

    def synchronize() -> None:
        if device_value.type == "cuda":
            torch.cuda.synchronize(device_value)
        elif device_value.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    if device_value.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_value)
    with torch.inference_mode():
        for _ in range(warmup):
            model(batch)
        synchronize()
        durations = []
        for _ in range(iterations):
            synchronize()
            start = time.perf_counter()
            model(batch)
            synchronize()
            durations.append(time.perf_counter() - start)
    durations_array = np.asarray(durations, dtype=np.float64)
    mean_latency = float(durations_array.mean())
    if device_value.type == "cuda":
        device_name = torch.cuda.get_device_name(device_value)
        peak_device_memory = int(torch.cuda.max_memory_allocated(device_value))
    elif device_value.type == "mps":
        device_name = "Apple Metal Performance Shaders"
        peak_device_memory = None
    else:
        device_name = platform.processor() or platform.machine() or "CPU"
        peak_device_memory = None
    result = {
        "schema_version": "1.0.0",
        "run_id": report["run_id"],
        "task": report["task"],
        "architecture": report["architecture"],
        "checkpoint_sha256": _digest(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "evaluation_data": "held-out test partition, normalized intensity arrays",
        "held_out_samples_loaded": sample_count,
        "sample_ids": sample_ids[:sample_count],
        "input_shape_nchw": [batch_size, 1, side, side],
        "device": str(device_value),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "warmup_runs": warmup,
        "timed_iterations": iterations,
        "latency_seconds": {
            "mean": mean_latency,
            "median": float(np.median(durations_array)),
            "p95": float(np.percentile(durations_array, 95)),
        },
        "throughput_samples_per_second": float(batch_size / mean_latency),
        "peak_device_memory_bytes": peak_device_memory,
        "memory_note": "Peak allocated device memory is reported for CUDA; CPU and MPS peak memory are not measured.",
        "limitations": ["Latency depends on this hardware, software runtime, input size, and batch size.", "No accuracy or scientific performance conclusion is produced by this profile."],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def extract_embeddings(
    run_dir: Path,
    manifest_path: Path,
    split_path: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    projections: tuple[str, ...] = ("pca",),
    tsne_max_samples: int = 5000,
) -> dict[str, Any]:
    """Extract flat classifier features and build explicitly scoped 2D projections."""
    import torch
    import torch.nn.functional as F

    run_dir, manifest_path, split_path, processed_dir, output_dir = map(
        Path, (run_dir, manifest_path, split_path, processed_dir, output_dir)
    )
    if batch_size < 1 or tsne_max_samples < 3:
        raise ValueError("batch size must be positive and the t-SNE sample cap at least three")
    if not projections or set(projections) - {"pca", "umap", "tsne"} or len(set(projections)) != len(projections):
        raise ValueError("projections must be a unique non-empty selection from pca, umap, and tsne")
    report_path, checkpoint_path = run_dir / "metrics.json", run_dir / "model.pt"
    if not report_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("run directory must contain metrics.json and model.pt")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task") not in {"closed-set-flat-classification", "flat-classification-with-open-set-evaluation"}:
        raise ValueError("Embedding extraction currently supports flat classification checkpoints")
    if _digest(manifest_path) != report.get("provenance", {}).get("sample_manifest_sha256"):
        raise ValueError("Manifest fingerprint does not match the experiment")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != report.get("architecture"):
        raise ValueError("Checkpoint architecture does not match its report")
    class_ids = [int(value) for value in checkpoint["class_ids"]]
    label_field = str(report["label_field"])
    manifest = pl.read_parquet(manifest_path)
    splits = pl.read_parquet(split_path)
    split_report_path = split_path.with_suffix(".json")
    if not split_report_path.is_file():
        raise FileNotFoundError("split JSON report is required beside the split manifest")
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    if split_report.get("manifest_sha256") != _digest(manifest_path):
        raise ValueError("Split report fingerprint does not match the sample manifest")
    if report.get("provenance", {}).get("split_manifest_sha256") != _digest(split_path):
        raise ValueError("Split fingerprint does not match the experiment")
    if not {"sample_id", label_field, "vessel_group_id"}.issubset(manifest.columns):
        raise ValueError("Manifest must contain sample ID, label, and vessel group fields")
    # Ingested manifests carry a null split_id placeholder. The immutable
    # split artifact is authoritative; drop the placeholder before joining.
    if "split_id" in manifest.columns:
        manifest = manifest.drop("split_id")
    rows = manifest.join(splits.select("sample_id", "split_id"), on="sample_id", how="inner")
    if rows.height != splits.height:
        raise ValueError("Split manifest contains samples absent from the dataset manifest")
    eligible = set(class_ids)
    selected_filter = pl.col(label_field).is_in(class_ids)
    open_set_protocol = report.get("task") == "flat-classification-with-open-set-evaluation"
    if open_set_protocol and "is_ship" in rows.columns:
        selected_filter = selected_filter | (pl.col("split_id").is_in(["unknown_validation", "unknown_test"]) & pl.col("is_ship").fill_null(False) & pl.col(label_field).is_not_null())
    selected = rows.filter(selected_filter).sort(["split_id", "sample_id"]).to_dicts()
    if not selected:
        raise ValueError("No labelled samples overlap the eligible training classes")
    if any(not re.fullmatch(r"[a-f0-9]{24}", str(row["sample_id"])) for row in selected):
        raise ValueError("Manifest sample IDs must use the canonical 24-character hexadecimal format")
    from .models import create_flat_model
    model = create_flat_model(checkpoint["architecture"], num_classes=len(class_ids), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    selected_device = torch.device(device)
    model.to(selected_device)
    side = int(checkpoint["input_size"])
    vectors: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    temperature = float(report.get("metrics", {}).get("calibration", {}).get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Experiment calibration temperature is invalid")
    for start in range(0, len(selected), batch_size):
        batch_rows = selected[start : start + batch_size]
        arrays = []
        for row in batch_rows:
            file_path = processed_dir / f"{row['sample_id']}.npy"
            if not file_path.is_file():
                raise FileNotFoundError(f"Missing processed image: {file_path}")
            image = np.load(file_path, allow_pickle=False)
            if image.ndim != 2 or not np.isfinite(image).all():
                raise ValueError(f"Expected finite 2D normalized intensity: {row['sample_id']}")
            image_tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))[None, None]
            if image.shape != (side, side):
                image_tensor = F.interpolate(image_tensor, size=(side, side), mode="bilinear", align_corners=False)
            arrays.append(image_tensor.squeeze(0))
        tensor = torch.stack(arrays).to(selected_device)
        with torch.inference_mode():
            feature_maps = model.forward_features(tensor)
            features = model.forward_head(feature_maps, pre_logits=True)
            logits = model.forward_head(feature_maps)
            probabilities = torch.softmax(logits / temperature, dim=1)
            predictions.extend(probabilities.argmax(dim=1).cpu().numpy())
            confidences.extend(probabilities.max(dim=1).values.cpu().numpy())
        vectors.extend(features.reshape(features.shape[0], -1).float().cpu().numpy())
    embeddings = np.asarray(vectors, dtype=np.float32)
    ids = np.asarray([row["sample_id"] for row in selected], dtype="U")
    labels = np.asarray([int(row[label_field]) for row in selected], dtype=np.int64)
    split_names = np.asarray([str(row["split_id"]) for row in selected], dtype="U")
    groups = np.asarray([str(row.get("vessel_group_id") or f"sample:{row['sample_id']}") for row in selected], dtype="U")
    predicted_class_ids = np.asarray(class_ids, dtype=np.int64)[np.asarray(predictions, dtype=np.int64)]
    confidence_values = np.asarray(confidences, dtype=np.float32)
    unknown_scores = 1.0 - confidence_values
    open_set_methods = (report.get("metrics", {}).get("open_set") or {}).get("methods", {})
    open_set_metadata = None
    if "max_softmax" in open_set_methods:
        open_set_metadata = {"method": "max_softmax", "threshold": float(open_set_methods["max_softmax"]["threshold_selection"]["threshold"]), "score_direction": "higher_is_unknown", "threshold_partition": "known_and_unknown_validation"}
    known_labels = np.asarray([int(label) in eligible for label in labels], dtype=bool)
    predicted_unknown = np.asarray([bool(open_set_metadata and value > open_set_metadata["threshold"]) for value in unknown_scores], dtype=bool)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all() or not np.isfinite(confidence_values).all():
        raise ValueError("Encoder returned invalid embeddings")
    train_mask = split_names == "train"
    projection_seed = int(report.get("seed", 42))
    projection_coordinates, projection_metadata = project_embeddings(embeddings, train_mask, projections, tsne_max_samples=tsne_max_samples, seed=projection_seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "embeddings.npz"
    np.savez_compressed(artifact_path, sample_ids=ids, labels=labels, predicted_labels=predicted_class_ids, known_labels=known_labels, confidence=confidence_values, unknown_scores=unknown_scores, predicted_unknown=predicted_unknown, split_ids=split_names, vessel_group_ids=groups, embeddings=embeddings, **{f"{name}_2d": coordinates for name, coordinates in projection_coordinates.items()}, class_ids=np.asarray(class_ids, dtype=np.int64))
    # Keep the retrieval matrix and group keys server-side; the API uses group
    # keys only to avoid returning another chip from the same vessel group.
    vectors_path = output_dir / "embedding-vectors.f32"
    embeddings.astype("<f4", copy=False).tofile(vectors_path)
    (output_dir / "embedding-groups.json").write_text(json.dumps(groups.tolist(), separators=(",", ":")) + "\n", encoding="utf-8")
    pca_coordinates = projection_coordinates.get("pca")
    point_rows = []
    for index, row in enumerate(selected):
        point_rows.append({
            "sample_id": str(ids[index]),
            "true_class_id": int(labels[index]),
            "predicted_class_id": int(predicted_class_ids[index]),
            "correct": bool(labels[index] == predicted_class_ids[index]),
            "known_class": bool(known_labels[index]),
            "confidence": float(confidence_values[index]),
            "unknown_score": float(unknown_scores[index]) if open_set_metadata else None,
            "predicted_unknown": bool(predicted_unknown[index]) if open_set_metadata else None,
            "split_id": str(split_names[index]),
            "x": float(pca_coordinates[index, 0]) if pca_coordinates is not None and np.isfinite(pca_coordinates[index]).all() else None,
            "y": float(pca_coordinates[index, 1]) if pca_coordinates is not None and np.isfinite(pca_coordinates[index]).all() else None,
            "projections": {name: [float(value) for value in coordinates[index]] if np.isfinite(coordinates[index]).all() else None for name, coordinates in projection_coordinates.items()},
            "polarization_mode": row.get("polarization_mode"),
            "vessel_length_m": row.get("vessel_length_m"),
        })
    points_file = output_dir / "embedding-points.json"
    points_file.write_text(json.dumps(point_rows, separators=(",", ":")) + "\n", encoding="utf-8")
    artifact = {
        "schema_version": "1.0.0",
        "run_id": report["run_id"],
        "architecture": report["architecture"],
        "label_field": label_field,
        "sample_count": int(len(ids)),
        "embedding_dimensions": int(embeddings.shape[1]),
        "pca_status": projection_metadata.get("pca", {}).get("status", "not_requested"),
        "projections": projection_metadata,
        "split_protocol": split_report.get("protocol"),
        "sample_manifest_sha256": _digest(manifest_path),
        "split_manifest_sha256": _digest(split_path),
        "model_checkpoint_sha256": _digest(checkpoint_path),
        "open_set": open_set_metadata,
        "artifact": artifact_path.name,
        "points": points_file.name,
        "retrieval": {"vectors": vectors_path.name, "groups": "embedding-groups.json", "dtype": "float32-le", "metric": "cosine", "same_group_excluded": True},
        "limitations": ["2D projections are exploratory and do not measure physical vessel similarity.", "PCA and UMAP are fit on training embeddings and held-out points are transformed; t-SNE is a stochastic all-displayed-data visualization without a held-out transform."],
    }
    (output_dir / "embeddings.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def evaluate_few_shot(
    embeddings_path: Path,
    *,
    n_way: int = 5,
    k_shot: int = 1,
    episodes: int = 500,
    seed: int = 42,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Evaluate train-only class prototypes on group-disjoint held-out episodes."""
    if min(n_way, k_shot, episodes) < 1 or metric not in {"cosine", "euclidean"}:
        raise ValueError("n_way, k_shot, episodes, or metric is invalid")
    with np.load(embeddings_path, allow_pickle=False) as bundle:
        embeddings = bundle["embeddings"].astype(np.float64)
        labels = bundle["labels"].astype(np.int64)
        splits = bundle["split_ids"].astype(str)
        groups = bundle["vessel_group_ids"].astype(str)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all() or not (len(labels) == len(splits) == len(groups) == len(embeddings)):
        raise ValueError("Embedding artifact arrays are malformed")
    train = splits == "train"
    query = splits == "test"
    train_groups = set(groups[train])
    query_groups = set(groups[query])
    overlap = train_groups & query_groups
    if overlap:
        raise ValueError(f"Train/test vessel groups overlap ({len(overlap)}); refusing few-shot evaluation")
    eligible: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for class_id in sorted(set(labels[train].tolist()) & set(labels[query].tolist())):
        support_rows = np.flatnonzero(train & (labels == class_id))
        query_rows = np.flatnonzero(query & (labels == class_id))
        support_group_count = len(set(groups[support_rows]))
        query_group_count = len(set(groups[query_rows]))
        if support_group_count >= k_shot and query_group_count >= 1:
            eligible[class_id] = (support_rows, query_rows)
    if len(eligible) < n_way:
        raise ValueError(f"Only {len(eligible)} classes have enough independent support and test groups for {n_way}-way {k_shot}-shot evaluation")
    rng = np.random.default_rng(seed)
    class_ids = np.asarray(sorted(eligible), dtype=np.int64)
    episode_scores: list[float] = []
    for _ in range(episodes):
        chosen = rng.choice(class_ids, size=n_way, replace=False)
        prototypes, episode_truth, query_features = [], [], []
        for class_id in chosen:
            support_rows, query_rows = eligible[int(class_id)]
            support_by_group: dict[str, list[int]] = {}
            query_by_group: dict[str, list[int]] = {}
            for row in support_rows:
                support_by_group.setdefault(groups[row], []).append(int(row))
            for row in query_rows:
                query_by_group.setdefault(groups[row], []).append(int(row))
            support_group_ids = np.asarray(list(support_by_group), dtype=object)
            query_group_ids = np.asarray(list(query_by_group), dtype=object)
            support_chosen = rng.choice(support_group_ids, size=k_shot, replace=False).tolist()
            query_candidates = [group for group in query_group_ids if group not in support_chosen]
            if not query_candidates:
                # All test groups are disjoint from train, so this only guards corrupt group IDs.
                raise ValueError("No query group remains after sampling independent support groups")
            support_indices = [rng.choice(support_by_group[group]) for group in support_chosen]
            query_group = str(rng.choice(np.asarray(query_candidates, dtype=object)))
            query_index = int(rng.choice(query_by_group[query_group]))
            prototype = embeddings[support_indices].mean(axis=0)
            prototypes.append(prototype)
            query_features.append(embeddings[query_index])
            episode_truth.append(int(np.flatnonzero(chosen == class_id)[0]))
        prototypes_array = np.asarray(prototypes)
        query_array = np.asarray(query_features)
        if metric == "cosine":
            prototypes_array /= np.maximum(np.linalg.norm(prototypes_array, axis=1, keepdims=True), 1e-12)
            query_array /= np.maximum(np.linalg.norm(query_array, axis=1, keepdims=True), 1e-12)
            scores = query_array @ prototypes_array.T
        else:
            scores = -np.sum((query_array[:, None, :] - prototypes_array[None, :, :]) ** 2, axis=2)
        episode_scores.append(float(np.mean(scores.argmax(axis=1) == np.asarray(episode_truth))))
    values = np.asarray(episode_scores)
    rng = np.random.default_rng(seed + 1)
    bootstrap = np.asarray([rng.choice(values, size=values.size, replace=True).mean() for _ in range(2000)])
    return {
        "schema_version": "1.0.0",
        "protocol": "group-disjoint-train-support-test-query-v1",
        "n_way": n_way,
        "k_shot": k_shot,
        "episodes": episodes,
        "metric": metric,
        "eligible_class_count": int(len(eligible)),
        "eligible_class_ids": class_ids.tolist(),
        "episode_macro_accuracy_mean": float(values.mean()),
        "episode_accuracy_ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "seed": seed,
        "support_partition": "train",
        "query_partition": "test",
        "group_overlap_count": 0,
        "limitations": ["Episode estimates are conditional on classes with sufficient independent vessel groups.", "The test partition is reused across episodes; this is a descriptive protocol, not an independent confidence interval over datasets."],
    }


def analyze_long_tail(run_dir: Path) -> dict[str, Any]:
    """Summarize flat test metrics by train-only independent-vessel support tiers."""
    run_dir = Path(run_dir)
    report_path = run_dir / "metrics.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Experiment report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task") not in {"closed-set-flat-classification", "flat-classification-with-open-set-evaluation"}:
        raise ValueError("Long-tail summaries currently support flat-classification reports")
    training_support = report.get("training_support_by_class", {})
    test_rows = report.get("metrics", {}).get("per_class", [])
    if not training_support or not test_rows:
        raise ValueError("Report lacks training support or per-class held-out metrics")
    records = []
    for row in test_rows:
        class_id = int(row["class_id"])
        support = training_support.get(str(class_id))
        if not support:
            continue
        records.append({**row, "class_id": class_id, "train_sample_support": int(support["samples"]), "train_vessel_group_support": int(support["vessel_groups"])})
    if not records:
        raise ValueError("No test classes overlap with recorded training support")
    values = np.asarray([row["train_vessel_group_support"] for row in records], dtype=np.float64)
    first, second = (float(value) for value in np.quantile(values, [1 / 3, 2 / 3]))
    tiers = {
        "tail": [row for row in records if row["train_vessel_group_support"] <= first],
        "medium": [row for row in records if first < row["train_vessel_group_support"] <= second],
        "head": [row for row in records if row["train_vessel_group_support"] > second],
    }
    tier_reports = {}
    for name, rows in tiers.items():
        tier_reports[name] = {
            "class_count": len(rows),
            "macro_f1": float(np.mean([row["f1"] for row in rows])) if rows else None,
            "mean_train_vessel_group_support": float(np.mean([row["train_vessel_group_support"] for row in rows])) if rows else None,
            "classes": sorted(rows, key=lambda row: row["class_id"]),
        }
    return {
        "schema_version": "1.0.0",
        "run_id": report["run_id"],
        "task": report["task"],
        "support_basis": "distinct known vessel groups in training partition",
        "support_cutpoints": {"tail_max_inclusive": first, "medium_max_inclusive": second},
        "tiers": tier_reports,
        "limitations": ["Tiers use empirical training-group support tertiles and can be empty when support values tie.", "The summary is conditional on eligible held-out classes; excluded and unseen classes are not assigned fabricated F1 scores."],
    }


def analyze_conditions(
    manifest_path: Path,
    run_dir: Path,
    output_path: Path,
    *,
    processed_dir: Path | None = None,
    bins: int = 4,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize real held-out accuracy by available acquisition conditions."""
    if bins < 2 or bootstrap_replicates < 100:
        raise ValueError("Use at least 2 bins and 100 group-bootstrap replicates")
    manifest_path, run_dir, output_path = Path(manifest_path), Path(run_dir), Path(output_path)
    report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if report.get("task") not in {"closed-set-flat-classification", "flat-classification-with-open-set-evaluation"}:
        raise ValueError("Acquisition analysis currently supports flat-classification runs")
    if _digest(manifest_path) != report.get("provenance", {}).get("sample_manifest_sha256"):
        raise ValueError("Manifest fingerprint does not match the experiment")
    with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as bundle:
        sample_ids = bundle["sample_ids"].astype(str)
        targets, predictions = bundle["targets"].astype(np.int64), bundle["predictions"].astype(np.int64)
    if not (len(sample_ids) == len(targets) == len(predictions)):
        raise ValueError("Test predictions have inconsistent array lengths")
    classes = np.asarray(report["class_ids"], dtype=np.int64)
    if targets.size and (targets.min() < 0 or predictions.min() < 0 or targets.max() >= len(classes) or predictions.max() >= len(classes)):
        raise ValueError("Test prediction indices do not match the experiment class map")
    frame = pl.read_parquet(manifest_path)
    if "sample_id" not in frame.columns or frame["sample_id"].n_unique() != frame.height:
        raise ValueError("Sample manifest must have unique sample IDs")
    lookup = {str(row["sample_id"]): row for row in frame.to_dicts()}
    missing = [sample_id for sample_id in sample_ids if sample_id not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} test prediction IDs are missing from the manifest")
    rows = []
    for sample_id, target, prediction in zip(sample_ids, targets, predictions, strict=True):
        row = dict(lookup[sample_id])
        row.update(sample_id=sample_id, true_class=int(classes[target]), predicted_class=int(classes[prediction]), correct=bool(target == prediction))
        length, width = row.get("vessel_length_m"), row.get("vessel_width_m")
        row["vessel_aspect_ratio"] = float(length) / float(width) if length is not None and width is not None and float(width) > 0 else None
        row["vessel_group_for_bootstrap"] = str(row.get("vessel_group_id") or f"sample:{sample_id}")
        rows.append(row)
    rng = np.random.default_rng(seed)
    conditions = [
        ("polarization_mode", "categorical"),
        ("scene_center_look_angle_deg", "quantile"),
        ("vessel_length_m", "quantile"),
        ("vessel_width_m", "quantile"),
        ("vessel_aspect_ratio", "quantile"),
    ]
    if processed_dir is not None:
        stats = {}
        for row in rows:
            path = Path(processed_dir) / f"{row['sample_id']}.npy"
            if not path.is_file():
                continue
            image = np.load(path, allow_pickle=False).astype(np.float64, copy=False)
            valid = image[np.isfinite(image)]
            if valid.size:
                stats[row["sample_id"]] = {"normalized_intensity_mean": float(valid.mean()), "normalized_intensity_std": float(valid.std()), "normalized_intensity_p95_minus_p5": float(np.quantile(valid, 0.95) - np.quantile(valid, 0.05))}
        for row in rows:
            row.update(stats.get(row["sample_id"], {}))
        conditions.extend((name, "quantile") for name in ("normalized_intensity_mean", "normalized_intensity_std", "normalized_intensity_p95_minus_p5"))
    result: dict[str, Any] = {
        "schema_version": "1.0.0",
        "run_id": report["run_id"],
        "evaluation_partition": "test",
        "sample_count": len(rows),
        "bootstrap_unit": "vessel_group_id; samples without verified group identity use sample-level units",
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "conditions": {},
        "unavailable": {},
        "interpretation": "Descriptive associations only; acquisition variables may be confounded with vessel class and scene composition.",
    }
    for condition, kind in conditions:
        present = [row for row in rows if row.get(condition) is not None and (kind != "quantile" or np.isfinite(float(row[condition])))]
        if not present:
            result["unavailable"][condition] = {"reason": "no non-null test observations"}
            continue
        if kind == "categorical":
            groups = {value: [row for row in present if str(row[condition]) == value] for value in sorted({str(row[condition]) for row in present})}
            binning = {"method": "observed categories"}
        else:
            values = np.asarray([float(row[condition]) for row in present])
            edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
            if len(edges) < 2:
                result["unavailable"][condition] = {"reason": "values do not vary enough to form bins", "sample_count": len(present)}
                continue
            labels = [f"[{edges[i]:.6g}, {edges[i+1]:.6g}{']' if i == len(edges)-2 else ')'}" for i in range(len(edges)-1)]
            indices = np.clip(np.digitize(values, edges[1:-1], right=False), 0, len(labels)-1)
            groups = {label: [row for row, index in zip(present, indices, strict=True) if index == i] for i, label in enumerate(labels)}
            binning = {"method": "quantile", "requested_bins": bins, "edges": edges.tolist()}
        bucket_reports = []
        for label, bucket in groups.items():
            if not bucket:
                continue
            by_group: dict[str, list[bool]] = {}
            for row in bucket:
                by_group.setdefault(row["vessel_group_for_bootstrap"], []).append(row["correct"])
            group_ids = list(by_group)
            sample_accuracy = float(np.mean([row["correct"] for row in bucket]))
            boot_values = []
            for _ in range(bootstrap_replicates):
                sampled_groups = rng.choice(len(group_ids), size=len(group_ids), replace=True)
                selected_values = [value for index in sampled_groups for value in by_group[group_ids[int(index)]]]
                boot_values.append(float(np.mean(selected_values)))
            boot = np.asarray(boot_values, dtype=np.float64)
            true_classes = sorted({row["true_class"] for row in bucket})
            per_class = [np.mean([row["correct"] for row in bucket if row["true_class"] == class_id]) for class_id in true_classes]
            confusion_classes = sorted({row["true_class"] for row in bucket} | {row["predicted_class"] for row in bucket})
            confusion = [[sum(row["true_class"] == true and row["predicted_class"] == predicted for row in bucket) for predicted in confusion_classes] for true in confusion_classes]
            bucket_reports.append({"bin": label, "sample_count": len(bucket), "independent_group_count": len(group_ids), "accuracy": sample_accuracy, "group_bootstrap_accuracy_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "macro_class_recall": float(np.mean(per_class)), "class_count": len(true_classes), "confusion_matrix_class_ids": confusion_classes, "confusion_matrix": confusion})
        result["conditions"][condition] = {"kind": kind, "binning": binning, "missing_test_samples": len(rows) - len(present), "observed_test_samples": len(present), "bins": bucket_reports, "note": "scene-center look angle is a scene-level approximation" if condition == "scene_center_look_angle_deg" else None}
    # Spacing fields are intentionally unavailable until their physical interpretation is verified.
    for field in ("range_pixel_spacing_m", "azimuth_pixel_spacing_m"):
        result["unavailable"][field] = {"reason": "source spacing fields have no verified range/azimuth mapping in current provenance"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

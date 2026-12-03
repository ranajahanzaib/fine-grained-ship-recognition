"""Dataset-backed multi-head vessel hierarchy training and evaluation."""
from __future__ import annotations

import json
import os
import platform
import secrets
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .training import _augment_sar_batch, _device_for, _sha256


def _class_weights(indices: list[int], width: int, torch: Any, device: Any) -> Any:
    counts = np.bincount(indices, minlength=width).astype(np.float64)
    weights = np.zeros(width, dtype=np.float64)
    present = counts > 0
    weights[present] = len(indices) / (int(present.sum()) * counts[present])
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def train_hierarchical(
    manifest: Path,
    split_manifest: Path,
    processed_dir: Path,
    output_root: Path,
    *,
    architecture: str = "resnet18",
    input_size: int = 224,
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 0.0003,
    min_class_support: int = 2,
    patience: int = 5,
    seed: int = 42,
    device: str = "auto",
    cpu_threads: int = 1,
    loss_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.1),
    pretrained: bool = False,
    scheduler: str = "none",
    gradient_accumulation_steps: int = 1,
    mixed_precision: bool = False,
    resume_from: Path | None = None,
    augmentation: str = "none",
    min_subcategory_confidence: float = 0.5,
) -> dict[str, Any]:
    """Train object/category/subcategory heads with parent consistency.

    Eligibility is derived from training support only. Category and subtype
    support counts require distinct, verified vessel groups. Non-ship samples
    contribute to the object head, but not to ship taxonomy heads.
    """
    try:
        import torch
        import torch.nn.functional as F
        import timm
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError("Training dependencies are missing. Install with `uv sync --group ml`.") from exc

    if min(input_size, epochs, batch_size, min_class_support, patience, cpu_threads) < 1:
        raise ValueError("input_size, epochs, batch_size, support, patience, and cpu_threads must be positive")
    if scheduler not in {"none", "cosine", "plateau"}:
        raise ValueError("scheduler must be none, cosine, or plateau")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if augmentation not in {"none", "intensity", "speckle", "rot90", "translate", "context_mask"}:
        raise ValueError("augmentation must be none, intensity, speckle, rot90, translate, or context_mask")
    if not 0 <= min_subcategory_confidence <= 1:
        raise ValueError("min_subcategory_confidence must be in [0, 1]")
    for required in (manifest, split_manifest):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed arrays not found: {processed_dir}")
    split_report_path = split_manifest.with_suffix(".json")
    if not split_report_path.is_file():
        raise ValueError("Immutable split report is required beside the Parquet split manifest")
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    manifest_hash = _sha256(manifest)
    if split_report.get("manifest_sha256") != manifest_hash:
        raise ValueError("Split report fingerprint does not match the sample manifest")

    samples = pl.read_parquet(manifest)
    splits = pl.read_parquet(split_manifest)
    required_columns = {"sample_id", "image_checksum", "vessel_group_id", "is_ship", "category_id", "subcategory_id"}
    if missing := required_columns - set(samples.columns):
        raise ValueError(f"Sample manifest missing columns: {sorted(missing)}")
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
    if joined.height != splits.height:
        raise ValueError("Split manifest refers to samples absent from the dataset manifest")
    required_splits = {"train", "validation", "calibration", "test"}
    if set(joined["split_id"].drop_nulls().unique().to_list()) != required_splits:
        raise ValueError("Hierarchical training requires train, validation, calibration, and test partitions")
    for key in ("vessel_group_id", "image_checksum"):
        leaked = (
            joined.filter(pl.col(key).is_not_null())
            .group_by(key)
            .agg(pl.col("split_id").n_unique().alias("partitions"))
            .filter(pl.col("partitions") > 1)
        )
        if leaked.height:
            raise ValueError(f"Split leakage detected across {key}: {leaked.height} group(s)")

    train_rows = joined.filter(pl.col("split_id") == "train").to_dicts()
    if not train_rows:
        raise ValueError("Training partition is empty")
    # An unknown vessel identity is not counted as an independent vessel.
    category_counts: dict[int, dict[str, Any]] = {}
    subtype_counts: dict[tuple[int, int], dict[str, Any]] = {}
    for row in train_rows:
        if row.get("is_ship") and row.get("category_id") is not None:
            category = int(row["category_id"])
            category_counts.setdefault(category, {"samples": 0, "vessels": set()})["samples"] += 1
            if row.get("vessel_group_id"):
                category_counts[category]["vessels"].add(row["vessel_group_id"])
            if row.get("subcategory_id") is not None:
                subtype = (category, int(row["subcategory_id"]))
                subtype_counts.setdefault(subtype, {"samples": 0, "vessels": set()})["samples"] += 1
                if row.get("vessel_group_id"):
                    subtype_counts[subtype]["vessels"].add(row["vessel_group_id"])
    eligible_subtypes = sorted(
        subtype for subtype, support in subtype_counts.items()
        if support["samples"] >= min_class_support and len(support["vessels"]) >= min_class_support
    )
    eligible_categories = sorted(
        category for category, support in category_counts.items()
        if support["samples"] >= min_class_support
        and len(support["vessels"]) >= min_class_support
        and any(subtype[0] == category for subtype in eligible_subtypes)
    )
    eligible_subtypes = [subtype for subtype in eligible_subtypes if subtype[0] in eligible_categories]
    if len(eligible_categories) < 2 or len(eligible_subtypes) < 2:
        raise ValueError("At least two parent categories and two child subcategories must meet training sample and independent-vessel support")
    category_to_index = {value: index for index, value in enumerate(eligible_categories)}
    subtype_to_index = {value: index for index, value in enumerate(eligible_subtypes)}
    parent_indices = [category_to_index[parent] for parent, _ in eligible_subtypes]
    class_support = {
        "category": {str(key): {"samples": value["samples"], "distinct_vessels": len(value["vessels"])} for key, value in category_counts.items()},
        "subcategory": {f"{key[0]}:{key[1]}": {"samples": value["samples"], "distinct_vessels": len(value["vessels"])} for key, value in subtype_counts.items()},
    }
    category_names: dict[str, str | None] = {}
    subcategory_names: dict[str, str | None] = {}
    for category in eligible_categories:
        values=sorted({str(row["category_name"]).strip() for row in train_rows if row.get("category_id")==category and row.get("category_name")})
        category_names[str(category)]=values[0] if len(values)==1 else None
    for parent, child in eligible_subtypes:
        values=sorted({str(row["subcategory_name"]).strip() for row in train_rows if row.get("category_id")==parent and row.get("subcategory_id")==child and row.get("subcategory_name")})
        subcategory_names[f"{parent}:{child}"]=values[0] if len(values)==1 else None

    rows_by_partition: dict[str, list[dict[str, Any]]] = {name: [] for name in ("train", "validation", "calibration", "test")}
    for row in joined.to_dicts():
        if row["is_ship"] is None:
            continue
        sample_id = str(row["sample_id"])
        path = processed_dir / f"{sample_id}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing processed input: {path}")
        category = int(row["category_id"]) if row.get("category_id") is not None else None
        subcategory = int(row["subcategory_id"]) if row.get("subcategory_id") is not None else None
        row["_path"] = str(path)
        row["_object_target"] = int(bool(row["is_ship"]))
        row["_category_target"] = category_to_index.get(category, -1)
        row["_subcategory_target"] = subtype_to_index.get((category, subcategory), -1) if category is not None and subcategory is not None else -1
        rows_by_partition[row["split_id"]].append(row)
    if any(not rows_by_partition[name] for name in ("train", "validation", "test")):
        raise ValueError("Object head requires non-empty train, validation, and test partitions")
    train_object_targets = [row["_object_target"] for row in rows_by_partition["train"]]
    if set(train_object_targets) != {0, 1}:
        raise ValueError("Object head requires both ship and non-ship examples in the training partition")
    for head in ("category", "subcategory"):
        if not any(row[f"_{head}_target"] >= 0 for row in rows_by_partition["validation"]):
            raise ValueError(f"No eligible {head} labels occur in the validation partition")
        if not any(row[f"_{head}_target"] >= 0 for row in rows_by_partition["test"]):
            raise ValueError(f"No eligible {head} labels occur in the test partition")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    chosen_device = _device_for(torch, device)
    if mixed_precision and chosen_device.type != "cuda":
        raise ValueError("mixed precision is currently supported only on CUDA; omit --mixed-precision for CPU or MPS")
    if chosen_device.type == "cpu":
        torch.set_num_threads(cpu_threads)

    class HierarchicalDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            image = np.load(row["_path"], allow_pickle=False)
            if image.ndim != 2 or min(image.shape) < 1 or not np.isfinite(image).all():
                raise ValueError(f"Expected a finite 2D normalized-intensity array for {row['sample_id']}")
            values = torch.from_numpy(np.asarray(image, dtype=np.float32))[None, None]
            if image.shape != (input_size, input_size):
                values = F.interpolate(values, size=(input_size, input_size), mode="bilinear", align_corners=False)
            targets = torch.tensor([row["_object_target"], row["_category_target"], row["_subcategory_target"]], dtype=torch.long)
            return values.squeeze(0), targets, row["sample_id"]

    loaders = {
        name: DataLoader(HierarchicalDataset(rows), batch_size=batch_size, shuffle=name == "train", num_workers=0)
        for name, rows in rows_by_partition.items()
    }

    from .models import create_hierarchical_model
    model = create_hierarchical_model(architecture, category_count=len(eligible_categories), subcategory_count=len(eligible_subtypes), pretrained=pretrained, parent_indices=parent_indices, parent_conditioned=True).to(chosen_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    lr_scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if scheduler == "cosine" else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=max(1, patience // 2)) if scheduler == "plateau" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    target_columns = [[row[f"_{head}_target"] for row in rows_by_partition["train"]] for head in ("object", "category", "subcategory")]
    class_weights = (
        _class_weights(target_columns[0], 2, torch, chosen_device),
        _class_weights([value for value in target_columns[1] if value >= 0], len(eligible_categories), torch, chosen_device),
        _class_weights([value for value in target_columns[2] if value >= 0], len(eligible_subtypes), torch, chosen_device),
    )
    from .hierarchy import hierarchical_loss, decode_hierarchy
    resume_signature = {"architecture": architecture, "hierarchical_head": "parent-conditioned-v1", "pretrained": pretrained, "category_ids": eligible_categories, "subcategory_ids": eligible_subtypes, "input_size": input_size, "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate, "epochs": epochs, "patience": patience, "min_class_support": min_class_support, "loss_weights": list(loss_weights), "scheduler": scheduler, "gradient_accumulation_steps": gradient_accumulation_steps, "mixed_precision": mixed_precision, "augmentation": augmentation, "min_subcategory_confidence": min_subcategory_confidence, "sample_manifest_sha256": manifest_hash, "split_manifest_sha256": _sha256(split_manifest)}
    if resume_from is None:
        run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{architecture}-hier-{secrets.token_hex(3)}"
        run_dir = output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        best_loss = float("inf"); no_improvement = 0; history = []; start_epoch = 1; resumed = False
    else:
        resume_path = resume_from.resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        saved = torch.load(resume_path, map_location=chosen_device, weights_only=True)
        if saved.get("resume_signature") != resume_signature:
            raise ValueError("Resume checkpoint configuration or dataset/split fingerprints do not match this run")
        run_id = str(saved.get("run_id", "")); run_dir = resume_path.parent
        if not run_id or run_dir.name != run_id or not (run_dir / "model.pt").is_file():
            raise ValueError("Resume checkpoint must belong to a run directory with its best model.pt")
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if lr_scheduler is not None:
            lr_scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        best_loss = float(saved["best_loss"]); no_improvement = int(saved["epochs_without_improvement"])
        history = list(saved["history"]); start_epoch = int(saved["epoch"]) + 1; resumed = True

    def forward_batch(values: Any, targets: Any):
        logits = model(values.to(chosen_device))
        targets = targets.to(chosen_device)
        losses = hierarchical_loss(
            *logits, targets[:, 0], targets[:, 1], targets[:, 2], parent_indices,
            weights=loss_weights, class_weights=class_weights, parent_conditioned=True,
        )
        return logits, targets, losses

    def evaluate(loader: Any, collect: bool = False):
        model.eval()
        sums = {name: 0.0 for name in ("total", "object", "category", "subcategory", "consistency")}
        seen = 0
        truth = [[], [], []]
        prediction = [[], [], []]
        ids: list[str] = []
        logits_by_head: list[list[list[float]]] = [[], [], []]
        with torch.no_grad():
            for values, targets, batch_ids in loader:
                logits, targets, losses = forward_batch(values, targets)
                count = len(batch_ids)
                seen += count
                for name, loss in losses.items():
                    sums[name] += float(loss.item()) * count
                for head, head_logits in enumerate(logits):
                    mask = targets[:, head] >= 0
                    truth[head].extend(targets[mask, head].cpu().tolist())
                    if head == 2:
                        conditional_predictions = []
                        for row_logits, category_target, subtype_target in zip(head_logits, targets[:, 1], targets[:, 2]):
                            if subtype_target < 0 or category_target < 0:
                                continue
                            child_indices = [index for index, parent in enumerate(parent_indices) if parent == int(category_target)]
                            conditional_predictions.append(child_indices[int(row_logits[child_indices].argmax())])
                        prediction[head].extend(conditional_predictions)
                    else:
                        prediction[head].extend(head_logits[mask].argmax(1).cpu().tolist())
                    if collect:
                        logits_by_head[head].extend(head_logits.cpu().tolist())
                if collect:
                    ids.extend(batch_ids)
        metrics = {f"{name}_loss": value / max(seen, 1) for name, value in sums.items()}
        for name, head in zip(("object", "category", "subcategory"), range(3)):
            if truth[head]:
                metrics[f"{name}_accuracy"] = accuracy_score(truth[head], prediction[head])
                metrics[f"{name}_macro_f1"] = f1_score(truth[head], prediction[head], average="macro", zero_division=0)
        result = {"metrics": metrics, "truth": truth, "prediction": prediction}
        if collect:
            result.update({"sample_ids": ids, "logits": [np.asarray(values, dtype=np.float64) for values in logits_by_head]})
        return result

    for epoch in range(start_epoch, epochs + 1):
        epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
        model.train()
        train_total = 0.0
        seen = 0
        batch_count = len(loaders["train"])
        pending = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (values, targets, _) in enumerate(loaders["train"]):
            values = _augment_sar_batch(values.to(chosen_device), augmentation, torch)
            with torch.autocast(device_type=chosen_device.type, dtype=torch.float16, enabled=mixed_precision):
                _, _, losses = forward_batch(values, targets)
            scaler.scale(losses["total"] / gradient_accumulation_steps).backward()
            pending += 1
            if pending == gradient_accumulation_steps or batch_index + 1 == batch_count:
                if pending < gradient_accumulation_steps:
                    scaler.unscale_(optimizer)
                    correction = gradient_accumulation_steps / pending
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            train_total += float(losses["total"].item()) * len(values)
            seen += len(values)
        validation = evaluate(loaders["validation"])["metrics"]
        record = {"epoch": epoch, "train_total_loss": train_total / max(seen, 1), **{f"validation_{key}": value for key, value in validation.items()}}
        if lr_scheduler is not None:
            lr_scheduler.step(validation["total_loss"]) if scheduler == "plateau" else lr_scheduler.step()
        record["learning_rate"] = epoch_learning_rate
        record["next_learning_rate"] = float(optimizer.param_groups[0]["lr"])
        history.append(record)
        if validation["total_loss"] < best_loss:
            best_loss = validation["total_loss"]
            no_improvement = 0
            temporary = run_dir / "checkpoint.tmp"
            torch.save({"state_dict": model.state_dict(), "architecture": architecture, "object_ids": [0, 1], "category_ids": eligible_categories, "subcategory_ids": eligible_subtypes, "parent_indices": parent_indices, "hierarchical_head": "parent-conditioned-v1", "input_size": input_size, "seed": seed}, temporary)
            temporary.replace(run_dir / "model.pt")
        else:
            no_improvement += 1
        latest = {"state_dict": model.state_dict(), "architecture": architecture, "object_ids": [0, 1], "category_ids": eligible_categories, "subcategory_ids": eligible_subtypes, "parent_indices": parent_indices, "hierarchical_head": "parent-conditioned-v1", "input_size": input_size, "seed": seed, "run_id": run_id, "resume_signature": resume_signature, "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None, "scaler_state_dict": scaler.state_dict(), "epoch": epoch, "best_loss": best_loss, "epochs_without_improvement": no_improvement, "history": history}
        temporary = run_dir / "latest-checkpoint.tmp"; torch.save(latest, temporary); temporary.replace(run_dir / "latest-checkpoint.pt")
        if no_improvement >= patience:
            break

    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=chosen_device, weights_only=True)["state_dict"])
    calibration = evaluate(loaders["calibration"], collect=True)
    test = evaluate(loaders["test"], collect=True)
    from .calibration import fit_temperature, calibration_metrics
    temperatures: dict[str, float] = {}
    calibration_report: dict[str, Any] = {}
    # Calibration logits are collected for every sample, so select eligible
    # targets while preserving the deterministic partition order.
    def selected_targets(partition: str, head: int) -> np.ndarray:
        return np.asarray([row[f"_{('object','category','subcategory')[head]}_target"] for row in rows_by_partition[partition] if row[f"_{('object','category','subcategory')[head]}_target"] >= 0], dtype=np.int64)
    for head, name in ((0, "object"), (1, "category"), (2, "subcategory")):
        if name == "subcategory":
            continue
        labels = selected_targets("calibration", head)
        calibration_logits = calibration["logits"][head]
        # Filter full logits by eligible labels, preserving their sample order.
        all_labels = np.asarray([row[f"_{('object','category','subcategory')[head]}_target"] for row in rows_by_partition["calibration"]], dtype=np.int64)
        selected = all_labels >= 0
        calibration_logits = calibration_logits[selected]
        if labels.size >= 1 and np.unique(labels).size >= 2:
            temperature, fit_report = fit_temperature(calibration_logits, labels)
        else:
            temperature, fit_report = 1.0, {"status": "unavailable", "reason": "calibration partition has fewer than two eligible classes", "samples": int(labels.size)}
        temperatures[name] = temperature
        calibration_report[name] = {"fit": fit_report, "temperature": temperature}
        if labels.size:
            calibration_report[name]["metrics"] = calibration_metrics(calibration_logits, labels, temperature=temperature)

    # Each child head is calibrated only against siblings under its known parent.
    calibration_subcategory_logits = calibration["logits"][2]
    calibration_subcategory_targets = np.asarray([row["_subcategory_target"] for row in rows_by_partition["calibration"]], dtype=np.int64)
    calibration_category_targets = np.asarray([row["_category_target"] for row in rows_by_partition["calibration"]], dtype=np.int64)
    parent_temperatures: list[float] = []
    parent_calibration: dict[str, Any] = {}
    for parent in range(len(eligible_categories)):
        children = np.flatnonzero(np.asarray(parent_indices) == parent)
        child_to_local = {int(child): index for index, child in enumerate(children)}
        rows = (calibration_category_targets == parent) & np.isin(calibration_subcategory_targets, children)
        labels = np.asarray([child_to_local[int(value)] for value in calibration_subcategory_targets[rows]], dtype=np.int64)
        logits = calibration_subcategory_logits[rows][:, children]
        if labels.size and np.unique(labels).size >= 2:
            temperature, fit_report = fit_temperature(logits, labels)
            metrics = calibration_metrics(logits, labels, temperature=temperature)
        else:
            temperature = 1.0
            fit_report = {"status": "unavailable", "reason": "parent calibration partition has fewer than two eligible child classes", "samples": int(labels.size)}
            metrics = calibration_metrics(logits, labels, temperature=temperature) if labels.size else None
        parent_temperatures.append(float(temperature))
        parent_calibration[str(eligible_categories[parent])] = {"category_index": parent, "child_count": int(len(children)), "fit": fit_report, "temperature": float(temperature), "metrics": metrics}
    temperatures["subcategory"] = 1.0
    calibration_report["subcategory"] = {"fit": {"status": "parent_conditioned"}, "temperature": 1.0, "temperatures_by_parent": parent_calibration}

    test_report: dict[str, Any] = {}
    for head, name in ((0, "object"), (1, "category"), (2, "subcategory")):
        labels = np.asarray(test["truth"][head], dtype=np.int64)
        predictions = np.asarray(test["prediction"][head], dtype=np.int64)
        test_report[name] = {
            "sample_count": int(labels.size),
            "accuracy": float(accuracy_score(labels, predictions)) if labels.size else None,
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)) if labels.size else None,
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)) if labels.size else None,
        }
        if name == "subcategory":
            test_report[name]["prediction_basis"] = "child_head_conditioned_on_true_parent"
    for head, name in ((1, "category"),):
        test_labels = np.asarray(test["truth"][head], dtype=np.int64)
        all_labels = np.asarray([row[f"_{('object','category','subcategory')[head]}_target"] for row in rows_by_partition["test"]], dtype=np.int64)
        test_logits_for_head = test["logits"][head][all_labels >= 0]
        if test_labels.size:
            test_report[name]["calibrated"] = calibration_metrics(test_logits_for_head, test_labels, temperature=temperatures[name])
    test_subcategory_targets = np.asarray([row["_subcategory_target"] for row in rows_by_partition["test"]], dtype=np.int64)
    test_category_targets = np.asarray([row["_category_target"] for row in rows_by_partition["test"]], dtype=np.int64)
    test_subcategory_logits = test["logits"][2]
    calibrated_subcategory_test: dict[str, Any] = {}
    for parent in range(len(eligible_categories)):
        children = np.flatnonzero(np.asarray(parent_indices) == parent)
        child_to_local = {int(child): index for index, child in enumerate(children)}
        rows = (test_category_targets == parent) & np.isin(test_subcategory_targets, children)
        labels = np.asarray([child_to_local[int(value)] for value in test_subcategory_targets[rows]], dtype=np.int64)
        if labels.size:
            calibrated_subcategory_test[str(eligible_categories[parent])] = calibration_metrics(
                test_subcategory_logits[rows][:, children], labels, temperature=parent_temperatures[parent]
            )
    test_report["subcategory"]["calibrated_by_parent"] = calibrated_subcategory_test
    category_logits = test["logits"][1]
    subcategory_logits = test["logits"][2]
    from scipy.special import softmax
    calibrated_category_probabilities = softmax(category_logits / temperatures["category"], axis=1)
    from .hierarchy import parent_conditioned_probabilities
    calibrated_subcategory_probabilities = parent_conditioned_probabilities(calibrated_category_probabilities, subcategory_logits, parent_indices, parent_temperatures)
    decoded = decode_hierarchy(calibrated_category_probabilities, calibrated_subcategory_probabilities, parent_indices, min_subcategory_confidence=min_subcategory_confidence)
    category_truth_all = np.asarray([row["_category_target"] for row in rows_by_partition["test"]], dtype=np.int64)
    subcategory_truth_all = np.asarray([row["_subcategory_target"] for row in rows_by_partition["test"]], dtype=np.int64)
    eligible_category = category_truth_all >= 0
    eligible_subcategory = subcategory_truth_all >= 0
    decoded_category = np.asarray([item["category_index"] for item in decoded], dtype=np.int64)
    decoded_subcategory = np.asarray([-1 if item["subcategory_index"] is None else item["subcategory_index"] for item in decoded], dtype=np.int64)
    test_report["taxonomy_constrained"] = {
        "category_accuracy": float(accuracy_score(category_truth_all[eligible_category], decoded_category[eligible_category])) if eligible_category.any() else None,
        "subcategory_accuracy": float(accuracy_score(subcategory_truth_all[eligible_subcategory], decoded_subcategory[eligible_subcategory])) if eligible_subcategory.any() else None,
        "category_consistent_predictions": int(sum(item["subcategory_index"] is None or parent_indices[item["subcategory_index"]] == item["category_index"] for item, eligible in zip(decoded, eligible_category) if eligible)),
        "sample_count": int(eligible_category.sum()),
        "coarse_fallback_count": int(sum(item["resolution"] == "category" for item, eligible in zip(decoded, eligible_category) if eligible)),
        "minimum_subcategory_confidence": min_subcategory_confidence,
        "confidence_basis": "temperature-scaled child probability conditional on the predicted parent",
    }
    test_sample_ids = test["sample_ids"]
    test_rows = rows_by_partition["test"]
    test_object_logits, test_category_logits, test_subcategory_logits = test["logits"]
    object_truth_all = np.asarray([row["_object_target"] for row in test_rows], dtype=np.int64)
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        sample_ids=np.asarray(test_sample_ids),
        object_targets=object_truth_all,
        category_targets=category_truth_all,
        subcategory_targets=subcategory_truth_all,
        object_logits=test_object_logits,
        category_logits=test_category_logits,
        subcategory_logits=test_subcategory_logits,
        taxonomy_decoded_category=decoded_category,
        taxonomy_decoded_subcategory=decoded_subcategory,
        taxonomy_subcategory_confidence=np.asarray([item.get("subcategory_confidence", 0.0) for item in decoded], dtype=np.float32),
        category_ids=np.asarray(eligible_categories),
        subcategory_ids=np.asarray([f"{parent}:{child}" for parent, child in eligible_subtypes]),
    )
    report = {
        "artifact_schema": "sar-vessel-experiment-v1",
        "run_id": run_id,
        "dataset_version": "FUSAR-Ship-1.0",
        "split_protocol": split_report.get("protocol"),
        "split_seed": split_report.get("seed"),
        "task": "hierarchical-object-category-subcategory-classification",
        "hierarchical_head": "parent-conditioned-v1",
        "parent_subcategory_temperatures": parent_temperatures,
        "architecture": architecture,
        "pretrained": pretrained,
        "resumed": resumed,
        "training_options": {"scheduler": scheduler, "gradient_accumulation_steps": gradient_accumulation_steps, "mixed_precision": mixed_precision, "augmentation": augmentation},
        "min_subcategory_confidence": min_subcategory_confidence,
        "input_size": input_size,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_bytes": (run_dir / "model.pt").stat().st_size,
        "seed": seed,
        "device": str(chosen_device),
        "software": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__},
        "epochs_completed": len(history),
        "class_ids": {"category": eligible_categories, "subcategory": [f"{parent}:{child}" for parent, child in eligible_subtypes]},
        "class_names": {"category": category_names, "subcategory": subcategory_names},
        "subcategory_parent_indices": parent_indices,
        "training_support": class_support,
        "partition_samples": {name: len(rows) for name, rows in rows_by_partition.items()},
        "metrics": {"validation_best_loss": best_loss, "calibration": calibration_report, "test": test_report},
        "training_history": history,
        "provenance": {"sample_manifest_sha256": manifest_hash, "split_manifest_sha256": _sha256(split_manifest), "split_report_sha256": _sha256(split_report_path)},
        "limitations": ["Closed-set hierarchy; no unknown-class rejection was evaluated.", "Taxonomy eligibility uses training-only sample and known-vessel support.", "Preprocessing uses per-image normalized intensity; these outputs are not calibrated backscatter.", "Results describe only the supplied dataset release and split; scene-held-out and cross-satellite performance are not assessed."],
    }
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///./mlflow.db")
    mlflow.set_experiment("SAR Vessel Recognition")
    with mlflow.start_run(run_name=run_id) as mlflow_run:
        mlflow.log_params({"architecture": architecture, "task": report["task"], "seed": seed, "input_size": input_size, "batch_size": batch_size, "learning_rate": learning_rate, "min_class_support": min_class_support, "scheduler": scheduler, "gradient_accumulation_steps": gradient_accumulation_steps, "mixed_precision": mixed_precision, "augmentation": augmentation, "sample_manifest_sha256": manifest_hash, "split_manifest_sha256": report["provenance"]["split_manifest_sha256"]})
        for head, values in test_report.items():
            for metric, value in values.items():
                if isinstance(value, (int, float)) and value is not None:
                    mlflow.log_metric(f"test.{head}.{metric}", float(value))
        mlflow.set_tags({"task": report["task"], "pretrained": str(pretrained).lower(), "dataset_version": "FUSAR-Ship-1.0"})
        report["tracking"] = {"provider": "MLflow", "run_id": mlflow_run.info.run_id, "status": "FINISHED"}
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(run_dir / "metrics.json"), artifact_path="reports")
        mlflow.log_artifact(str(run_dir / "model.pt"), artifact_path="models")
        mlflow.log_artifact(str(run_dir / "test_predictions.npz"), artifact_path="predictions")
    return report

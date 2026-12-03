from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np


def explain_sample(
    run_dir: Path,
    sample_id: str,
    processed_dir: Path,
    output_dir: Path,
    *,
    method: str = "integrated_gradients",
    target_class_id: int | None = None,
    steps: int = 48,
    occlusion_size: int = 24,
    occlusion_stride: int = 12,
    device: str = "cpu",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Create signed input attribution or occlusion sensitivity for one SAR chip."""
    import torch
    import torch.nn.functional as F

    if method not in {"integrated_gradients", "occlusion", "grad_cam", "grad_cam_pp"}:
        raise ValueError("method must be integrated_gradients, occlusion, grad_cam, or grad_cam_pp")
    if not re.fullmatch(r"[a-f0-9]{24}", sample_id):
        raise ValueError("sample_id must use the canonical 24-character hexadecimal format")
    if steps < 2 or min(occlusion_size, occlusion_stride) < 1:
        raise ValueError("steps and occlusion window parameters must be positive")
    run_dir, processed_dir, output_dir = Path(run_dir), Path(processed_dir), Path(output_dir)
    report_path, checkpoint_path = run_dir / "metrics.json", run_dir / "model.pt"
    if not report_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("run directory must contain metrics.json and model.pt")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task") not in {"closed-set-flat-classification", "flat-classification-with-open-set-evaluation"}:
        raise ValueError("Explanation methods currently support flat classifier checkpoints")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_ids = [int(value) for value in checkpoint["class_ids"]]
    from .models import create_flat_model
    model = create_flat_model(checkpoint["architecture"], num_classes=len(class_ids), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval().to(torch.device(device))
    image_path = processed_dir / f"{sample_id}.npy"
    if not image_path.is_file():
        raise FileNotFoundError(f"Processed SAR sample not found: {image_path}")
    image = np.load(image_path, allow_pickle=False).astype(np.float32, copy=False)
    if image.ndim != 2 or not np.isfinite(image).all() or float(image.min()) < 0 or float(image.max()) > 1:
        raise ValueError("Expected finite 2D normalized intensity values in [0, 1]")
    tensor = torch.from_numpy(image.copy()).unsqueeze(0).unsqueeze(0).to(torch.device(device))
    side = int(checkpoint["input_size"])
    if tensor.shape[-2:] != (side, side):
        tensor = F.interpolate(tensor, size=(side, side), mode="bilinear", align_corners=False)
    with torch.no_grad():
        logits = model(tensor)
        predicted_index = int(logits.argmax(1).item())
    if target_class_id is None:
        target_index = predicted_index
    else:
        if target_class_id not in class_ids:
            raise ValueError(f"Target class {target_class_id} is not supported by this checkpoint")
        target_index = class_ids.index(target_class_id)
    baseline = torch.zeros_like(tensor)
    attribution: np.ndarray
    target_layer_name: str | None = None
    if method == "integrated_gradients":
        gradient_sum = torch.zeros_like(tensor)
        alphas = torch.linspace(0.0, 1.0, steps, device=tensor.device)
        for index, alpha in enumerate(alphas):
            interpolated = (baseline + alpha * (tensor - baseline)).detach().requires_grad_(True)
            score = model(interpolated)[0, target_index]
            gradient = torch.autograd.grad(score, interpolated, retain_graph=False, create_graph=False)[0]
            weight = 0.5 if index in {0, steps - 1} else 1.0
            gradient_sum += weight * gradient.detach()
        attribution = ((tensor - baseline) * gradient_sum / (steps - 1)).squeeze().detach().cpu().numpy()
    elif method == "occlusion":
        with torch.no_grad():
            reference_score = float(model(tensor)[0, target_index].item())
        side_h, side_w = tensor.shape[-2:]
        window_h, window_w = min(occlusion_size, side_h), min(occlusion_size, side_w)
        starts_y = list(range(0, max(1, side_h - window_h + 1), occlusion_stride))
        starts_x = list(range(0, max(1, side_w - window_w + 1), occlusion_stride))
        if starts_y[-1] != side_h - window_h:
            starts_y.append(side_h - window_h)
        if starts_x[-1] != side_w - window_w:
            starts_x.append(side_w - window_w)
        total_map = np.zeros((side_h, side_w), dtype=np.float64)
        counts = np.zeros((side_h, side_w), dtype=np.float64)
        for y in starts_y:
            for x in starts_x:
                occluded = tensor.clone()
                occluded[:, :, y : y + window_h, x : x + window_w] = 0.0
                with torch.no_grad():
                    score = float(model(occluded)[0, target_index].item())
                total_map[y : y + window_h, x : x + window_w] += reference_score - score
                counts[y : y + window_h, x : x + window_w] += 1
        attribution = (total_map / np.maximum(counts, 1)).astype(np.float32)
    else:
        # Grad-CAM is defined here for spatial feature maps produced by a
        # convolutional layer. Transformer token attribution needs a separate,
        # architecture-validated implementation and is not approximated here.
        convolutional_layers = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Conv2d)
        ]
        if not convolutional_layers:
            raise ValueError(f"{method} requires a convolutional feature layer")
        target_layer_name, target_layer = convolutional_layers[-1]
        activations: list[torch.Tensor] = []
        hook = target_layer.register_forward_hook(
            lambda _module, _inputs, output: activations.append(output)
            if isinstance(output, torch.Tensor)
            else None
        )
        try:
            logits = model(tensor)
            if not activations or activations[-1].ndim != 4:
                raise ValueError("Selected CAM layer did not return a 2D spatial feature map")
            feature_map = activations[-1]
            gradients = torch.autograd.grad(
                logits[0, target_index], feature_map, retain_graph=False, create_graph=False
            )[0]
            if method == "grad_cam_pp":
                # With the exponential class score used in Grad-CAM++, the
                # higher-order terms reduce to powers of the first derivative
                # when the class score is locally linear in this feature map.
                gradient_squared = gradients.square()
                gradient_cubed = gradient_squared * gradients
                denominator = 2.0 * gradient_squared + (
                    feature_map * gradient_cubed
                ).sum(dim=(2, 3), keepdim=True)
                epsilon = torch.finfo(denominator.dtype).eps
                alpha = torch.where(
                    denominator > epsilon,
                    gradient_squared / denominator.clamp_min(epsilon),
                    torch.zeros_like(denominator),
                )
                channel_weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
            else:
                channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((channel_weights * feature_map).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(side, side), mode="bilinear", align_corners=False)
            maximum = cam.amax(dim=(2, 3), keepdim=True)
            cam = torch.where(maximum > 0, cam / maximum.clamp_min(torch.finfo(cam.dtype).eps), cam)
            attribution = cam.squeeze().detach().cpu().numpy().astype(np.float32, copy=False)
        finally:
            hook.remove()
    if attribution.shape != (side, side) or not np.isfinite(attribution).all():
        raise ValueError("Attribution method returned invalid values")
    attribution = F.interpolate(torch.from_numpy(attribution).float()[None, None], size=image.shape, mode="bilinear", align_corners=False).squeeze().numpy()
    predicted_class_id = class_ids[predicted_index]
    target_id = class_ids[target_index]
    reference_class_id = None
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = __import__("polars").read_parquet(manifest_path)
        if "sample_id" in manifest.columns and report.get("label_field") in manifest.columns:
            values = manifest.filter(__import__("polars").col("sample_id") == sample_id).get_column(report["label_field"]).drop_nulls().to_list()
            if values:
                reference_class_id = int(values[0])
    digest_builder = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest_builder.update(block)
    digest = digest_builder.hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{sample_id}-{method}.npz"
    overlay_path = output_dir / f"{sample_id}-{method}-overlay.png"
    np.savez_compressed(artifact_path, normalized_intensity=image, attribution=attribution.astype(np.float32), target_class_id=np.asarray(target_id), predicted_class_id=np.asarray(predicted_class_id))
    from PIL import Image

    intensity = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    base = np.repeat(intensity[..., None], 3, axis=2).astype(np.float32)
    scale = float(np.max(np.abs(attribution)))
    normalized = np.zeros_like(attribution, dtype=np.float32) if scale <= np.finfo(np.float32).eps else np.clip(attribution / scale, -1.0, 1.0)
    strength = np.abs(normalized)[..., None] * 0.72
    heat = np.zeros_like(base)
    heat[..., 0] = np.clip(normalized, 0, 1) * 255.0
    heat[..., 2] = np.clip(-normalized, 0, 1) * 255.0
    overlay = np.clip(base * (1.0 - strength) + heat * strength, 0, 255).astype(np.uint8)
    Image.fromarray(overlay, mode="RGB").save(overlay_path, format="PNG", optimize=True)
    metadata = {
        "schema_version": "1.0.0",
        "sample_id": sample_id,
        "method": method,
        "target_class_id": target_id,
        "predicted_class_id": predicted_class_id,
        "reference_class_id": reference_class_id,
        "model_version": report["run_id"],
        "checkpoint_sha256": digest,
        "baseline": (
            "all-zero normalized intensity"
            if method == "integrated_gradients"
            else "zero-valued occlusion windows"
            if method == "occlusion"
            else None
        ),
        "parameters": (
            {"steps": steps}
            if method == "integrated_gradients"
            else {"window": occlusion_size, "stride": occlusion_stride}
            if method == "occlusion"
            else {"target_layer": target_layer_name, "normalization": "per-sample-positive-maximum", "weighting": "grad_cam_pp_positive-gradient-alpha" if method == "grad_cam_pp" else "grad_cam_global-average-gradient"}
        ),
        "artifact": artifact_path.name,
        "overlay": overlay_path.name,
        "overlay_description": "Display-only intensity and attribution blend; positive attribution is red and negative attribution is blue.",
        "limitations": ["Attribution is not a segmentation mask.", "Attribution does not establish a causal explanation of model behavior.", "Zero baseline denotes the low end of normalized intensity and is not a radiometrically calibrated SAR background."] + (["Grad-CAM uses the final convolutional feature map and is supported for convolutional architectures; it is not validated for transformer token attribution."] if method in {"grad_cam", "grad_cam_pp"} else []),
    }
    (output_dir / f"{sample_id}-{method}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata

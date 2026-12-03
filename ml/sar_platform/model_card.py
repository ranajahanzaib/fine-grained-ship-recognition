from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def generate_model_card(run_dir: Path, output_path: Path | None = None) -> Path:
    """Generate a report-backed model card without adding unmeasured claims."""
    run_dir = Path(run_dir)
    report_path = run_dir / "metrics.json"
    if not report_path.is_file():
        raise FileNotFoundError("model card requires metrics.json")
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    artifact_name = str(report.get("model_artifact", "model.pt"))
    artifact_path = run_dir / artifact_name
    if not artifact_path.is_file():
        artifact_path = run_dir / "model.joblib"
        artifact_name = artifact_path.name
    if not artifact_path.is_file():
        raise FileNotFoundError("model card requires a reported model artifact")
    artifact_hash = hashlib.sha256()
    with artifact_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            artifact_hash.update(block)
    task = str(report.get("task", "unreported"))
    classes = report.get("class_ids")
    if classes is None:
        classes = report.get("class_to_index", {})
    metrics = report.get("metrics", {})
    input_description = report.get("input_description") or f"{report.get('input_size', 'unreported')} × {report.get('input_size', 'unreported')} single-channel normalized intensity"
    lines = [
        f"# Model card: {report.get('run_id', run_dir.name)}",
        "",
        "## Intended use",
        "",
        "Research on the recorded FUSAR-Ship dataset split. This model is not validated for operational maritime monitoring, targeting, or cross-satellite generalization.",
        "",
        "## Model details",
        "",
        f"- Task: `{task}`",
        f"- Architecture: `{report.get('architecture', 'unreported')}`",
        f"- Pretrained weights: `{report.get('pretrained', 'unreported')}`",
        f"- Input: `{input_description}`",
        f"- Dataset release: `{report.get('dataset_version', 'unreported')}`",
        f"- Label field: `{report.get('label_field', 'hierarchical')}`",
        f"- Eligible class IDs: `{json.dumps(classes, separators=(',', ':'))}`",
        f"- Model artifact: `{artifact_name}`",
        f"- {'Checkpoint' if artifact_name.endswith('.pt') else 'Model artifact'} SHA-256: `{artifact_hash.hexdigest()}`",
        "",
        "## Data and evaluation",
        "",
        f"- Split protocol: `{report.get('split_protocol', 'unreported')}`",
        f"- Split seed: `{report.get('split_seed', 'unreported')}`",
        f"- Partition sample counts: `{json.dumps(report.get('partition_samples', {}), sort_keys=True)}`",
        f"- Sample-manifest SHA-256: `{report.get('provenance', {}).get('sample_manifest_sha256', 'unreported')}`",
        f"- Split-manifest SHA-256: `{report.get('provenance', {}).get('split_manifest_sha256', 'unreported')}`",
        "",
        "## Recorded held-out results",
        "",
    ]
    test_metrics = metrics.get("test")
    lines.append("No held-out test metric is present in the report." if not test_metrics else "| Metric | Recorded value |\n| --- | ---: |")
    if isinstance(test_metrics, dict):
        for key, value in sorted(test_metrics.items()):
            if isinstance(value, (int, float)):
                lines.append(f"| `{key}` | {float(value):.6g} |")
            elif isinstance(value, dict):
                lines.append(f"| `{key}` | `{json.dumps(value, sort_keys=True, separators=(',', ':'))}` |")
    calibration = metrics.get("calibration")
    if calibration:
        lines.extend(["", "## Calibration", "", f"```json\n{json.dumps(calibration, indent=2, sort_keys=True)}\n```", ""])
    open_set = metrics.get("open_set")
    if open_set:
        lines.extend(["## Open-set evaluation", "", f"```json\n{json.dumps(open_set, indent=2, sort_keys=True)}\n```", ""])
    lines.extend(["## Limitations", ""])
    limitations = report.get("limitations", [])
    if limitations:
        lines.extend(f"- {item}" for item in limitations)
    else:
        lines.append("- The report does not contain additional model-specific limitations. Review the dataset release, split protocol, label quality and acquisition confounding before interpreting results.")
    lines.extend(["", "## Reproducibility", "", f"Run ID: `{report.get('run_id', run_dir.name)}`. See `metrics.json` for training parameters, software versions, provenance and complete metrics.", ""])
    output_path = output_path or run_dir / "MODEL_CARD.md"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    return Path(output_path)

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_flat_model(run_dir: Path, *, tolerance: float = 1e-4, open_set_method: str = "max_softmax") -> dict:
    """Export and CPU-verify a flat checkpoint without touching test imagery."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    run_dir = run_dir.resolve()
    checkpoint_path = run_dir / "model.pt"
    report_path = run_dir / "metrics.json"
    if not checkpoint_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("run directory must contain model.pt and metrics.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task") not in {"closed-set-flat-classification", "flat-classification-with-open-set-evaluation"}:
        raise ValueError("Only flat classification checkpoints are supported")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_ids = [int(value) for value in checkpoint["class_ids"]]
    if not class_ids or checkpoint.get("architecture") != report.get("architecture"):
        raise ValueError("Checkpoint architecture or class order is invalid")
    from .models import create_flat_model
    model = create_flat_model(checkpoint["architecture"], num_classes=len(class_ids), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    input_size = int(checkpoint["input_size"])
    if input_size < 1:
        raise ValueError("Checkpoint input size must be positive")
    sample = torch.linspace(0, 1, steps=2 * input_size * input_size, dtype=torch.float32).reshape(2, 1, input_size, input_size)
    with torch.inference_mode():
        expected = model(sample).cpu().numpy()
    output_path = run_dir / "model.onnx"
    temporary = run_dir / "model.onnx.tmp"
    try:
        torch.onnx.export(
            model,
            (sample[:1],),
            f=str(temporary),
            input_names=["normalized_intensity"],
            output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=32)},),
            opset_version=18,
            dynamo=True,
        )
        graph = onnx.load(str(temporary))
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        actual = session.run(["logits"], {"normalized_intensity": sample.numpy()})[0]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise RuntimeError("ONNX CPU output shape or values are invalid")
        max_error = float(np.max(np.abs(expected - actual)))
        if max_error > tolerance:
            raise RuntimeError(f"ONNX/PyTorch parity error {max_error:g} exceeds tolerance {tolerance:g}")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    calibration = report.get("metrics", {}).get("calibration", {})
    temperature = calibration.get("temperature", 1.0)
    if not isinstance(temperature, (float, int)) or temperature <= 0:
        raise ValueError("Calibration temperature must be positive")
    open_set_report = report.get("metrics", {}).get("open_set") or {}
    open_set_methods = open_set_report.get("methods", {})
    supported_open_set_methods={"max_softmax","max_logit","entropy","energy"}
    if open_set_method not in supported_open_set_methods:
        raise ValueError(f"open_set_method must be one of {sorted(supported_open_set_methods)}")
    selected_open_set = open_set_methods.get(open_set_method)
    if selected_open_set is not None and selected_open_set.get("status")=="unavailable":
        raise ValueError(f"Open-set method {open_set_method} is unavailable: {selected_open_set.get('reason','no details')}")
    open_set = None if selected_open_set is None else {
        "method": open_set_method,
        "threshold": float(selected_open_set["threshold_selection"]["threshold"]),
        "score_direction": "higher_is_unknown",
        "threshold_source": "known_and_unknown_validation",
    }
    contract = {
        "contract_version": "1.0.0",
        "model_id": report["run_id"],
        "model_version": "1.0.0",
        "task": "flat-classification",
        "framework": "onnx",
        "runtime": "onnxruntime-cpu",
        "architecture": checkpoint["architecture"],
        "input": {"name": "normalized_intensity", "dtype": "float32", "shape": [None, 1, input_size, input_size], "representation": "normalized intensity", "range": [0.0, 1.0], "normalization": "preprocess output; do not re-normalize"},
        "output": {"name": "logits", "dtype": "float32", "shape": [None, len(class_ids)], "class_ids": class_ids, "calibration_temperature": float(temperature)},
        "preprocessing_version": report.get("provenance", {}).get("preprocessing_configuration"),
        "taxonomy_version": report.get("dataset_version"),
        "dataset_fingerprint": report.get("provenance", {}).get("sample_manifest_sha256"),
        "split_fingerprint": report.get("provenance", {}).get("split_manifest_sha256"),
        "open_set": open_set,
        "artifacts": {"model": output_path.name, "model_sha256": _sha256(output_path), "checkpoint_sha256": _sha256(checkpoint_path)},
        "parity": {"checked_with": "onnxruntime CPUExecutionProvider", "samples": 2, "max_absolute_error": max_error, "tolerance": tolerance},
    }
    (run_dir / "model-contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return contract


def export_hierarchical_model(run_dir: Path, *, tolerance: float = 1e-4) -> dict:
    """Export three hierarchy heads to a parity-checked ONNX graph."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    run_dir=run_dir.resolve()
    checkpoint_path=run_dir/"model.pt"; report_path=run_dir/"metrics.json"
    if not checkpoint_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("run directory must contain model.pt and metrics.json")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task")!="hierarchical-object-category-subcategory-classification":
        raise ValueError("Only hierarchical classification checkpoints are supported")
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    categories=[int(value) for value in checkpoint["category_ids"]]
    subcategories=[tuple(map(int,value)) for value in checkpoint["subcategory_ids"]]
    parents=[int(value) for value in checkpoint["parent_indices"]]
    if len(parents)!=len(subcategories) or sorted(set(parents))!=list(range(len(categories))):
        raise ValueError("Checkpoint taxonomy parent mapping is invalid")
    from .models import create_hierarchical_model
    parent_conditioned=checkpoint.get("hierarchical_head")=="parent-conditioned-v1"
    model=create_hierarchical_model(checkpoint["architecture"],category_count=len(categories),subcategory_count=len(subcategories),parent_indices=parents if parent_conditioned else None,parent_conditioned=parent_conditioned)
    model.load_state_dict(checkpoint["state_dict"],strict=True); model.eval()
    input_size=int(checkpoint["input_size"])
    if input_size<1 or categories!=report.get("class_ids",{}).get("category"):
        raise ValueError("Checkpoint input size or category mapping does not match report")
    sample=torch.linspace(0,1,steps=2*input_size*input_size,dtype=torch.float32).reshape(2,1,input_size,input_size)
    names=("object_logits","category_logits","subcategory_logits")
    with torch.inference_mode(): expected=tuple(value.cpu().numpy() for value in model(sample))
    output_path=run_dir/"model.onnx"; temporary=run_dir/"model.onnx.tmp"
    try:
        torch.onnx.export(model,(sample[:1],),f=str(temporary),input_names=["normalized_intensity"],output_names=list(names),dynamic_shapes=({0:torch.export.Dim("batch",min=1,max=32)},),opset_version=18,dynamo=True)
        graph=onnx.load(str(temporary)); onnx.checker.check_model(graph)
        session=ort.InferenceSession(str(temporary),providers=["CPUExecutionProvider"])
        actual=session.run(list(names),{"normalized_intensity":sample.numpy()})
        if any(want.shape!=got.shape or not np.isfinite(got).all() for want,got in zip(expected,actual)):
            raise RuntimeError("ONNX hierarchy output shapes or values are invalid")
        errors=[float(np.max(np.abs(want-got))) for want,got in zip(expected,actual)]
        max_error=max(errors)
        if max_error>tolerance: raise RuntimeError(f"ONNX/PyTorch parity error {max_error:g} exceeds tolerance {tolerance:g}")
        temporary.replace(output_path)
    finally: temporary.unlink(missing_ok=True)
    calibration=report.get("metrics",{}).get("calibration",{})
    temperatures={name:float(calibration.get(name,{}).get("temperature",1.0)) for name in ("object","category","subcategory")}
    if any(not np.isfinite(value) or value<=0 for value in temperatures.values()): raise ValueError("Calibration temperatures must be positive and finite")
    minimum_confidence=float(report.get("min_subcategory_confidence",0.0))
    if not np.isfinite(minimum_confidence) or not 0.0<=minimum_confidence<=1.0: raise ValueError("Minimum subcategory confidence must be in [0, 1]")
    contract={"contract_version":"1.0.0","model_id":report["run_id"],"model_version":"1.0.0","task":"hierarchical-classification","framework":"onnx","runtime":"onnxruntime-cpu","architecture":checkpoint["architecture"],"input":{"name":"normalized_intensity","dtype":"float32","shape":[None,1,input_size,input_size],"representation":"normalized intensity","range":[0.0,1.0],"normalization":"preprocess output; do not re-normalize"},"outputs":{"object":{"name":names[0],"class_ids":[0,1],"calibration_temperature":temperatures["object"]},"category":{"name":names[1],"class_ids":categories,"calibration_temperature":temperatures["category"]},"subcategory":{"name":names[2],"head_structure":"parent-conditioned-v1" if parent_conditioned else "global-v1","class_ids":[f"{parent}:{child}" for parent,child in subcategories],"parent_indices":parents,"parent_temperatures":report.get("parent_subcategory_temperatures",[]),"calibration_temperature":temperatures["subcategory"],"min_confidence":minimum_confidence}},"preprocessing_version":report.get("provenance",{}).get("preprocessing_configuration"),"taxonomy_version":report.get("dataset_version"),"dataset_fingerprint":report.get("provenance",{}).get("sample_manifest_sha256"),"split_fingerprint":report.get("provenance",{}).get("split_manifest_sha256"),"artifacts":{"model":output_path.name,"model_sha256":_sha256(output_path),"checkpoint_sha256":_sha256(checkpoint_path)},"parity":{"checked_with":"onnxruntime CPUExecutionProvider","samples":2,"max_absolute_error":max_error,"tolerance":tolerance}}
    (run_dir/"model-contract.json").write_text(json.dumps(contract,indent=2)+"\n",encoding="utf-8")
    return contract

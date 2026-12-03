import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("method", ["grad_cam", "grad_cam_pp"])
def test_convolutional_cam_methods_emit_finite_input_sized_maps(tmp_path, method):
    from sar_platform.explain import explain_sample
    from sar_platform.models import create_flat_model

    run_dir = tmp_path / "run"
    processed = tmp_path / "processed"
    output = tmp_path / "explanations"
    run_dir.mkdir()
    processed.mkdir()
    model = create_flat_model("sar_small_cnn", num_classes=2)
    torch.save({"state_dict": model.state_dict(), "architecture": "sar_small_cnn", "class_ids": [2, 7], "input_size": 64}, run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps({"task": "closed-set-flat-classification", "run_id": "fixture-run", "label_field": "category_id"}))
    sample_id = "a" * 24
    np.save(processed / f"{sample_id}.npy", np.random.default_rng(3).random((48, 48), dtype=np.float32))

    metadata = explain_sample(run_dir, sample_id, processed, output, method=method, device="cpu")
    with np.load(output / metadata["artifact"], allow_pickle=False) as result:
        attribution = result["attribution"]
        assert result["normalized_intensity"].shape == (48, 48)
        assert attribution.shape == (48, 48)
        assert np.isfinite(attribution).all()
    assert metadata["method"] == method
    assert metadata["parameters"]["target_layer"]
    assert metadata["overlay"] == f"{sample_id}-{method}-overlay.png"
    assert Image.open(output / metadata["overlay"]).size == (48, 48)
    if method == "grad_cam_pp":
        assert metadata["parameters"]["weighting"] == "grad_cam_pp_positive-gradient-alpha"

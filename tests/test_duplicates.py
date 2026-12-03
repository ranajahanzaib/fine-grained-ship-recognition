import csv
import json
from pathlib import Path

import numpy as np
import polars as pl
import tifffile
from typer.testing import CliRunner

from sar_platform.cli import app
from sar_platform.duplicates import difference_hash, write_candidate_pairs


def test_difference_hash_is_robust_to_intensity_gain(tmp_path: Path):
    base = np.zeros((32, 32), dtype=np.uint16)
    base[5:14, 7:24] = 700
    base[19:26, 13:29] = 2500
    original = tmp_path / "original.tiff"
    brighter = tmp_path / "brighter.tiff"
    tifffile.imwrite(original, base)
    tifffile.imwrite(brighter, (base.astype(np.uint32) * 2).astype(np.uint16))
    assert difference_hash(original) == difference_hash(brighter)


def test_candidate_report_marks_matches_for_review_only(tmp_path: Path):
    source = tmp_path / "raw"
    source.mkdir()
    image = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(source / "a.tiff", image)
    tifffile.imwrite(source / "b.tiff", image * 2)
    records = [
        {"sample_id": "a" * 24, "image_path": "a.tiff"},
        {"sample_id": "b" * 24, "image_path": "b.tiff"},
    ]
    output = tmp_path / "candidates.csv"
    report = write_candidate_pairs(records, source, output, threshold=0)
    assert report["candidate_pairs"] == 1
    with output.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["hamming_distance"] == "0"
    assert row["verified"] == ""


def test_candidate_limit_does_not_leave_a_partial_file(tmp_path: Path):
    source = tmp_path / "raw"
    source.mkdir()
    image = np.tile(np.arange(32, dtype=np.uint16), (32, 1))
    for name in ("a", "b", "c"):
        tifffile.imwrite(source / f"{name}.tiff", image)
    records = [{"sample_id": f"{name}" * 24, "image_path": f"{name}.tiff"} for name in ("a", "b", "c")]
    output = tmp_path / "candidates.csv"
    try:
        write_candidate_pairs(records, source, output, threshold=0, max_candidates=1)
    except ValueError as exc:
        assert "safety limit" in str(exc)
    else:
        raise AssertionError("expected candidate limit to stop the audit")
    assert not output.exists()
    assert not output.with_suffix(".csv.tmp").exists()


def test_split_joins_only_verified_near_duplicate_pairs(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [
        {
            "sample_id": f"{index:024x}",
            "is_ship": True,
            "vessel_group_id": f"vessel-{index}",
            "image_checksum": f"checksum-{index}",
            "category_id": index % 2,
            "subcategory_id": index,
            "split_id": None,
        }
        for index in range(8)
    ]
    manifest = tmp_path / "samples.parquet"
    pl.DataFrame(rows).write_parquet(manifest)
    review = tmp_path / "review.csv"
    review.write_text(
        "sample_id_a,sample_id_b,hamming_distance,verified\n"
        f"{rows[0]['sample_id']},{rows[1]['sample_id']},2,true\n"
        f"{rows[2]['sample_id']},{rows[3]['sample_id']},1,\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["split", "--manifest", str(manifest), "--verified-near-duplicates", str(review), "--seed", "91"])
    assert result.exit_code == 0, result.output
    artifact = tmp_path / "data/splits/connected-vessel-duplicate-v2-seed-91.parquet"
    assignments = dict(pl.read_parquet(artifact).select("sample_id", "split_id").iter_rows())
    report = json.loads(artifact.with_suffix(".json").read_text(encoding="utf-8"))
    assert assignments[rows[0]["sample_id"]] == assignments[rows[1]["sample_id"]]
    assert report["verified_near_duplicate_pair_count"] == 1
    assert report["verified_near_duplicate_links_sha256"]

"""Conservative visual near-duplicate candidates for SAR chips.

The difference hash is only a review aid. Candidate pairs must be confirmed
against the source imagery before they are used to connect evaluation groups.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
from PIL import Image


def difference_hash(path: Path) -> int:
    """Return a gain-tolerant 64-bit difference hash for a 2D TIFF chip."""
    image = np.asarray(tifffile.imread(path))
    if np.iscomplexobj(image):
        image = np.abs(image)
    if image.ndim != 2:
        raise ValueError("visual duplicate audit currently requires a single-band 2D TIFF")
    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("image has fewer than two finite pixels")
    low, high = np.percentile(values, [1, 99])
    if not np.isfinite(low + high) or high <= low:
        raise ValueError("image has no usable intensity range")
    scaled = np.clip((np.asarray(image, dtype=np.float64) - low) / (high - low), 0, 1)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    pixels = np.round(scaled * 255).astype(np.uint8)
    reduced = np.asarray(Image.fromarray(pixels).resize((9, 8), Image.Resampling.LANCZOS))
    bits = reduced[:, 1:] > reduced[:, :-1]
    result = 0
    for bit in bits.ravel():
        result = (result << 1) | int(bit)
    return result


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


class _HashTree:
    """BK-tree supports radius queries without comparing every pair."""

    def __init__(self) -> None:
        self.root: tuple[int, list[str], dict[int, tuple]] | None = None

    def add(self, value: int, sample_id: str) -> None:
        if self.root is None:
            self.root = (value, [sample_id], {})
            return
        node = self.root
        while True:
            distance = hamming_distance(value, node[0])
            if distance == 0:
                node[1].append(sample_id)
                return
            child = node[2].get(distance)
            if child is None:
                node[2][distance] = (value, [sample_id], {})
                return
            node = child

    def query(self, value: int, radius: int) -> Iterable[tuple[str, int]]:
        if self.root is None:
            return
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = hamming_distance(value, node[0])
            if distance <= radius:
                for sample_id in node[1]:
                    yield sample_id, distance
            minimum, maximum = distance - radius, distance + radius
            stack.extend(child for edge, child in node[2].items() if minimum <= edge <= maximum)


def write_candidate_pairs(
    records: list[dict], source: Path, output: Path, *, threshold: int = 6,
    max_candidates: int = 1_000_000,
) -> dict[str, int | str]:
    """Write a reviewable CSV of dHash matches; never auto-confirms a pair."""
    if not 0 <= threshold <= 16:
        raise ValueError("dHash threshold must be between 0 and 16 bits")
    if max_candidates < 1:
        raise ValueError("candidate limit must be positive")
    tree = _HashTree()
    skipped = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    candidate_count = 0
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("sample_id_a", "sample_id_b", "hamming_distance", "verified"))
            writer.writeheader()
            for row in records:
                sample_id = str(row["sample_id"])
                path = (source / str(row["image_path"])).resolve()
                if not path.is_relative_to(source.resolve()):
                    skipped += 1
                    continue
                try:
                    value = difference_hash(path)
                except (OSError, ValueError, tifffile.TiffFileError):
                    skipped += 1
                    continue
                for other_id, distance in tree.query(value, threshold):
                    candidate_count += 1
                    if candidate_count > max_candidates:
                        raise ValueError(
                            f"near-duplicate candidates exceed the {max_candidates:,}-pair safety limit; "
                            "use a stricter --threshold or raise --max-candidates after reviewing available storage"
                        )
                    left, right = sorted((sample_id, other_id))
                    writer.writerow({"sample_id_a": left, "sample_id_b": right, "hamming_distance": distance, "verified": ""})
                tree.add(value, sample_id)
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "fingerprinted_samples": len(records) - skipped,
        "skipped_samples": skipped,
        "candidate_pairs": candidate_count,
        "hamming_threshold_bits": threshold,
        "max_candidate_pairs": max_candidates,
        "candidate_file": str(output),
        "status": "review_required",
    }

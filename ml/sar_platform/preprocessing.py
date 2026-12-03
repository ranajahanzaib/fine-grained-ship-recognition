"""SAR intensity transforms with explicit representation choices.

Outputs are normalized intensity arrays, not calibrated backscatter products.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

Representation = Literal["native", "amplitude", "intensity"]


@dataclass(frozen=True)
class PreprocessConfig:
    representation: Representation = "native"
    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    log_compress: bool = False
    crop_size: int | None = None
    nodata: float | None = None

    def validate(self) -> None:
        if not (0 <= self.lower_percentile < self.upper_percentile <= 100):
            raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100")
        if self.crop_size is not None and self.crop_size < 1:
            raise ValueError("crop_size must be positive")


def _single_band(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    # TIFF libraries often represent grayscale as (H, W, 1) or (1, H, W).
    if image.ndim == 3 and 1 in image.shape:
        return np.squeeze(image)
    raise ValueError(f"Expected a single-band image, received shape {image.shape}")


def preprocess_array(
    image: np.ndarray, config: PreprocessConfig = PreprocessConfig()
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 normalized intensity [0, 1] and its valid-pixel mask."""
    config.validate()
    values = _single_band(image)
    if config.representation == "native":
        if np.iscomplexobj(values):
            raise ValueError("Complex input requires an explicit amplitude or intensity transform")
        transformed = values.astype(np.float64, copy=False)
    elif config.representation == "amplitude":
        transformed = np.abs(values).astype(np.float64, copy=False)
    elif config.representation == "intensity":
        magnitude = np.abs(values).astype(np.float64, copy=False)
        transformed = magnitude * magnitude
    else:
        raise ValueError(f"Unsupported representation: {config.representation}")

    valid = np.isfinite(transformed)
    if config.nodata is not None:
        valid &= values != config.nodata
    if not valid.any():
        raise ValueError("Image contains no valid pixels")
    if config.log_compress:
        if np.any(transformed[valid] < 0):
            raise ValueError("Log compression requires non-negative intensity values")
        transformed = np.log1p(transformed)

    lo, hi = np.percentile(
        transformed[valid], [config.lower_percentile, config.upper_percentile]
    )
    result = np.zeros(transformed.shape, dtype=np.float32)
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        result[valid] = np.clip((transformed[valid] - lo) / (hi - lo), 0, 1)
    valid &= np.isfinite(transformed)

    if config.crop_size is not None:
        h, w = result.shape
        size = config.crop_size
        if size > h or size > w:
            raise ValueError(f"crop_size {size} exceeds image dimensions {w}x{h}")
        y0, x0 = (h - size) // 2, (w - size) // 2
        result = result[y0 : y0 + size, x0 : x0 + size]
        valid = valid[y0 : y0 + size, x0 : x0 + size]
    return result, valid


def render_source_preview(
    image: np.ndarray,
    *,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    max_side: int = 2048,
    nodata: float | None = None,
) -> np.ndarray:
    """Create an 8-bit display derivative from a single-band source TIFF.

    This view is independently stretched for visual inspection. It is not a
    calibrated backscatter product and is never used as model input.
    """
    from PIL import Image

    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("Preview percentiles must satisfy 0 <= lower < upper <= 100")
    if max_side < 1:
        raise ValueError("Preview max_side must be positive")
    values = _single_band(np.asarray(image))
    if np.iscomplexobj(values):
        values = np.abs(values)
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    if not valid.any():
        raise ValueError("Source image contains no finite pixels")
    low, high = np.percentile(values[valid], [lower_percentile, upper_percentile])
    output = np.zeros(values.shape, dtype=np.uint8)
    if high > low:
        scaled = np.clip((values[valid] - low) / (high - low), 0, 1)
        output[valid] = np.round(scaled * 255).astype(np.uint8)
    preview = Image.fromarray(output)
    if max(preview.size) > max_side:
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(preview, dtype=np.uint8)


def config_record(config: PreprocessConfig) -> dict[str, object]:
    """Serializable processing parameters for artifact provenance."""
    config.validate()
    return asdict(config)

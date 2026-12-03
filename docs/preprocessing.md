# SAR preprocessing

The CLI builds model-input derivatives from the TIFFs indexed in the sample manifest:

```sh
uv run sar-platform preprocess --source data/raw --manifest data/manifests/samples.parquet
```

It writes per-sample float32 NPY arrays and valid-pixel masks under `data/processed/fusar-v1/`, plus `preprocess-report.json`. Grayscale, 256-pixel thumbnail derivatives are written under `data/thumbnails/` for the local sample explorer. Source TIFFs are not changed. The report labels values as **normalized intensity**, never calibrated backscatter.

The pipeline requires one image band (singleton channel dimensions are squeezed); it refuses to combine channels implicitly. `--representation` selects `native`, `amplitude`, or `intensity`; complex arrays require an explicit amplitude or intensity transform. Percentile clipping defaults to 1 and 99, `--log-compress` applies `log1p` to nonnegative values, `--nodata` masks a known source nodata value, and `--crop-size` applies a centered square crop. Invalid pixels are represented as zero in the array and retained as false in the parallel mask.

Statistics are computed per image for this display/model-input transform. Training-set-only normalization statistics, resampling and filtering are not implemented. Preprocessing also writes a separate 8-bit grayscale display derivative from the source TIFF to `data/source-previews/`, using a configurable percentile stretch; complex arrays are displayed by magnitude. This derivative is for visual comparison only, is not calibrated backscatter and is never used as a model input. The source TIFF remains unchanged. Inspect representation and TIFF calibration metadata before interpreting pixel values scientifically.

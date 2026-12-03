from __future__ import annotations
import csv, hashlib, json, os, re, zipfile
from pathlib import Path, PurePosixPath
from typing import Any
import polars as pl
import numpy as np
import tifffile
import typer
from rich import print
from .preprocessing import PreprocessConfig, config_record, preprocess_array, render_source_preview

app = typer.Typer(help="Reproducible local FUSAR-Ship dataset utilities.")
TIFFS={".tif", ".tiff"}
SHIP_RE=re.compile(r"Ship_C(?P<category>\d+)S(?P<subcategory>\d+)N(?P<number>\d+)", re.I)

def digest_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()

def write_public_split_index(manifest: Path, split_path: Path, split_rows: list[dict[str, Any]], report: dict[str, Any]) -> None:
    """Write a sample-ID-only split lookup for the local research interface."""
    index={
        "schema_version":"1.0.0",
        "protocol":report["protocol"],
        "seed":report.get("seed"),
        "manifest_sha256":report["manifest_sha256"],
        "split_sha256":digest_file(split_path),
        "assignment_count":len(split_rows),
        "assignments":{str(row["sample_id"]):str(row["split_id"]) for row in split_rows},
    }
    sidecar=split_path.with_suffix(".public.json")
    sidecar.write_text(json.dumps(index,separators=(",",":"))+"\n",encoding="utf-8")
    active_index=Path(manifest).parent/"samples.public-splits.json"
    temporary=active_index.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({**index,"assignment_artifact":sidecar.name},separators=(",",":"))+"\n",encoding="utf-8")
    temporary.replace(active_index)

def clean_num(value: Any) -> float | None:
    if value is None or str(value).strip() in {"", "-", "NA", "N/A", "null"}: return None
    try: return float(str(value).strip())
    except (ValueError, TypeError): return None

def metadata_index(root: Path) -> dict[str, dict[str, Any]]:
    found={}
    for file in root.rglob("*"):
        if file.suffix.lower() not in {".csv", ".xlsx", ".xls"}: continue
        try:
            if file.suffix.lower() == ".csv":
                with file.open(encoding="utf-8-sig", newline="") as stream:
                    rows=list(csv.DictReader(stream))
            else:
                rows=pl.read_excel(file).to_dicts()
            for row in rows:
                for field in ("path", "id"):
                    value=row.get(field)
                    if value is not None and str(value).strip():
                        name=str(value).replace("\\", "/").split("/")[-1]
                        found[name]=row
                        found.setdefault(Path(name).stem,row)
        except Exception: continue
    return found

def metadata_taxonomy_names(value: Any) -> tuple[str | None, str | None]:
    """Read documented parent/child label names from the metadata `path` field."""
    if value is None:
        return None, None
    parts=[part.strip() for part in str(value).replace("\\", "/").split("/") if part.strip()]
    if parts and Path(parts[-1]).suffix.lower() in TIFFS:
        parts.pop()
    if len(parts)<2:
        return None, None
    return parts[-2], parts[-1]

@app.command()
def import_archive(archive: Path, destination: Path = Path("data/raw")):
    """Safely extract a ZIP archive into a new local directory."""
    archive=archive.resolve(); destination=destination.resolve()
    if not archive.is_file() or not zipfile.is_zipfile(archive): raise typer.BadParameter("Expected a readable ZIP archive")
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            p=PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts: raise typer.BadParameter(f"Unsafe archive member: {item.filename}")
            mode=(item.external_attr >> 16) & 0o170000
            if mode == 0o120000: raise typer.BadParameter(f"Symlink member refused: {item.filename}")
        destination.mkdir(parents=True, exist_ok=True)
        zf.extractall(destination)
    print(f"[green]Archive extracted safely[/green] to {destination}")


@app.command("data-fetch")
def data_fetch():
    """Explain the manual FUSAR-Ship acquisition path when no verified API exists."""
    print("FUSAR-Ship acquisition requires manual use of the source-hosted download links; this command does not automate authentication or redistribute the dataset.")
    print("Source: https://emwlab.fudan.edu.cn/resources/list.htm")
    print("After reviewing the source terms and downloading the archive, run: make data-import ARCHIVE=/path/to/fusar-ship.zip")

@app.command()
def ingest(source: Path = Path("data/raw"), output: Path = Path("data/manifests")):
    """Validate local TIFFs and write a provenance-rich Parquet manifest/report."""
    source=source.resolve(); output.mkdir(parents=True, exist_ok=True)
    if not source.is_dir(): raise typer.BadParameter(f"Source directory not found: {source}")
    meta=metadata_index(source); files=sorted(p for p in source.rglob("*") if p.suffix.lower() in TIFFS)
    records=[]; corrupt=[]; fingerprint=hashlib.sha256()
    for path in files:
        rel=path.relative_to(source).as_posix(); checksum=digest_file(path); fingerprint.update(rel.encode()); fingerprint.update(checksum.encode())
        m=meta.get(path.name) or meta.get(path.stem) or {}
        flags=[]
        try:
            with tifffile.TiffFile(path) as tif:
                page=tif.pages[0]; shape=page.shape; dtype=str(page.dtype)
                if len(shape)<2: raise ValueError("TIFF has fewer than two dimensions")
                height,width=int(shape[-2]),int(shape[-1]); channels=int(shape[-3]) if len(shape)>2 else 1
                if not page.asarray().size: raise ValueError("empty image")
        except Exception as exc:
            corrupt.append({"path":rel,"error":str(exc)}); flags.append("tiff_decode_error"); height=width=channels=None; dtype=None
        match=SHIP_RE.search(path.stem); raw_id=str(m.get("id") or path.stem)
        mmsi=str(m.get("mmsi") or "").strip()
        vessel_id=hashlib.sha256(mmsi.encode()).hexdigest()[:20] if mmsi and mmsi.lower() not in {"nan","none","null"} else None
        category_name,subcategory_name=metadata_taxonomy_names(m.get("path")) if match else (None,None)
        if not m: flags.append("metadata_missing")
        records.append({"sample_id":hashlib.sha256((rel+checksum).encode()).hexdigest()[:24],"source_sample_id":raw_id,"image_path":rel,"image_checksum":checksum,"image_width":width,"image_height":height,"image_dtype":dtype,"channel_count":channels,"is_ship":bool(match or path.name.lower().startswith("ship_")),"category_id":int(match.group("category")) if match else None,"category_name":category_name,"subcategory_id":int(match.group("subcategory")) if match else None,"subcategory_name":subcategory_name,"taxonomy_path":f"{category_name}/{subcategory_name}" if category_name and subcategory_name else None,"vessel_group_id":vessel_id,"scene_id":None,"vessel_length_m":clean_num(m.get("length")),"vessel_width_m":clean_num(m.get("width")),"polarization_mode":m.get("polarMode") or None,"scene_center_look_angle_deg":clean_num(m.get("centerLookAngle")),"range_pixel_spacing_m":None,"azimuth_pixel_spacing_m":None,"source_height_spacing_m":clean_num(m.get("heightspace")),"source_width_spacing_m":clean_num(m.get("widthspace")),"split_id":None,"quality_flags":flags,"dataset_version":"FUSAR-Ship-1.0"})
    if not records: print("[yellow]No TIFF images discovered.[/yellow]")
    df=pl.DataFrame(records, infer_schema_length=None) if records else pl.DataFrame(schema={"sample_id":pl.String,"image_path":pl.String,"quality_flags":pl.List(pl.String)})
    manifest=output/"samples.parquet"; df.write_parquet(manifest)
    public_fields=("sample_id","image_width","image_height","image_dtype","channel_count","is_ship","category_id","subcategory_id","vessel_length_m","vessel_width_m","polarization_mode","scene_center_look_angle_deg","quality_flags")
    public_rows=[{key:row.get(key) for key in public_fields} for row in records]
    (output/"samples.public.json").write_text(json.dumps(public_rows,separators=(",",":")),encoding="utf-8")
    category_counts={}
    for row in records:
        category=row.get("category_id")
        if category is not None: category_counts[str(category)]=category_counts.get(str(category),0)+1
    dtype_counts={}
    dimension_counts={}
    for row in records:
        if row.get("image_dtype"): dtype_counts[row["image_dtype"]]=dtype_counts.get(row["image_dtype"],0)+1
        dimensions=f"{row.get('image_width')}x{row.get('image_height')}" if row.get("image_width") and row.get("image_height") else "unreadable"
        dimension_counts[dimensions]=dimension_counts.get(dimensions,0)+1
    checksum_counts={}
    for row in records: checksum_counts[row["image_checksum"]]=checksum_counts.get(row["image_checksum"],0)+1
    report={"schema_version":"1.0.0","dataset_version":"FUSAR-Ship-1.0","source_directory":str(source),"dataset_fingerprint_sha256":fingerprint.hexdigest(),"discovered_tiffs":len(files),"valid_tiffs":len(files)-len(corrupt),"corrupt_tiffs":corrupt,"observed_ship_samples":sum(row["is_ship"] for row in records),"observed_nonship_samples":sum(not row["is_ship"] for row in records),"observed_category_code_counts":category_counts,"image_dtype_counts":dtype_counts,"image_dimension_counts":dimension_counts,"duplicate_samples_beyond_unique_checksums":sum(count-1 for count in checksum_counts.values() if count>1),"metadata_rows_indexed":len(meta),"missing_metadata":sum("metadata_missing" in r["quality_flags"] for r in records),"published_reference":{"all_chips":16144,"ais_ship_chips":6252,"primary_categories":15,"subcategories":98},"warning":"Published reference values are not local observed counts. Scene IDs and physical spacing were not inferred."}
    (output/"ingest-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"[green]Manifest:[/green] {manifest} ({len(files)} TIFFs; {len(corrupt)} decode failures)")
    print(f"[green]Report:[/green] {output/'ingest-report.json'}")

@app.command()
def preprocess(
    source: Path = Path("data/raw"),
    manifest: Path = Path("data/manifests/samples.parquet"),
    output: Path = Path("data/processed/fusar-v1"),
    thumbnail_dir: Path = Path("data/thumbnails"),
    source_preview_dir: Path = Path("data/source-previews"),
    representation: str = typer.Option("native", help="native, amplitude, or intensity"),
    lower_percentile: float = typer.Option(1.0),
    upper_percentile: float = typer.Option(99.0),
    log_compress: bool = typer.Option(False),
    crop_size: int | None = typer.Option(None),
    nodata: float | None = typer.Option(None),
):
    """Write normalized single-band NPY model inputs and valid-pixel masks."""
    if not manifest.is_file():
        raise typer.BadParameter(f"Manifest not found: {manifest}")
    try:
        config = PreprocessConfig(
            representation=representation,  # type: ignore[arg-type]
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
            log_compress=log_compress,
            crop_size=crop_size,
            nodata=nodata,
        )
        config.validate()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    source = source.resolve()
    frame = pl.read_parquet(manifest)
    output.mkdir(parents=True, exist_ok=True)
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    source_preview_dir.mkdir(parents=True, exist_ok=True)
    written = []
    skipped = []
    preview_skipped = []
    for row in frame.to_dicts():
        try:
            relative = Path(row["image_path"])
            image_path = (source / relative).resolve()
            if not image_path.is_relative_to(source):
                raise ValueError("manifest image path escapes source directory")
            image = tifffile.imread(image_path)
            normalized, valid = preprocess_array(image, config)
            sample_id = str(row["sample_id"])
            if not re.fullmatch(r"[a-f0-9]{24}", sample_id):
                raise ValueError("invalid sample_id in manifest")
            np.save(output / f"{sample_id}.npy", normalized, allow_pickle=False)
            np.save(output / f"{sample_id}.mask.npy", valid, allow_pickle=False)
            from PIL import Image
            thumbnail=Image.fromarray(np.round(normalized*255).astype(np.uint8),mode="L")
            thumbnail.thumbnail((256,256),Image.Resampling.LANCZOS)
            thumbnail.save(thumbnail_dir/f"{sample_id}.png",format="PNG",optimize=True)
            written.append(sample_id)
            try:
                preview_values = render_source_preview(image, lower_percentile=lower_percentile, upper_percentile=upper_percentile, nodata=nodata)
                Image.fromarray(preview_values).save(source_preview_dir/f"{sample_id}.png",format="PNG",optimize=True)
            except Exception as exc:
                preview_skipped.append({"sample_id": sample_id, "reason": str(exc)})
        except Exception as exc:
            skipped.append({"sample_id": row.get("sample_id"), "reason": str(exc)})

    ingestion_report=manifest.parent/"ingest-report.json"
    dataset_fingerprint=json.loads(ingestion_report.read_text()).get("dataset_fingerprint_sha256") if ingestion_report.is_file() else None
    report = {
        "schema_version": "1.0.0",
        "representation_label": "normalized intensity",
        "configuration": config_record(config),
        "source_manifest": str(manifest),
        "source_dataset_fingerprint": dataset_fingerprint,
        "outputs_are_lossless_float32_normalized_derivatives": True,
        "thumbnail_directory":str(thumbnail_dir),
        "thumbnail_label":"normalized intensity, grayscale; not calibrated backscatter",
        "source_preview_directory":str(source_preview_dir),
        "source_preview_label":"source TIFF display stretch, 8-bit grayscale; not calibrated backscatter or model input",
        "source_previews_written":len(written)-len(preview_skipped),
        "source_previews_skipped":preview_skipped,
        "written_samples": len(written),
        "skipped_samples": skipped,
    }
    (output / "preprocess-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[green]Preprocessed:[/green] {len(written)} samples; {len(skipped)} skipped; {output}")


@app.command()
def train(
    manifest: Path = Path("data/manifests/samples.parquet"),
    split_manifest: Path = Path("data/splits/connected-vessel-duplicate-v2-seed-42.parquet"),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output_root: Path = Path("artifacts/models"),
    label: str = typer.Option("category_id", help="category_id or subcategory_id"),
    architecture: str = typer.Option("resnet18", help="A timm architecture name or sar_small_cnn"),
    input_size: int = typer.Option(224),
    epochs: int = typer.Option(20),
    batch_size: int = typer.Option(16),
    learning_rate: float = typer.Option(0.0003),
    min_class_support: int = typer.Option(2),
    patience: int = typer.Option(5),
    seed: int = typer.Option(42),
    device: str = typer.Option("auto", help="auto, cpu, cuda, or mps"),
    cpu_threads: int = typer.Option(1, help="CPU intra-op threads"),
    loss_type: str = typer.Option("weighted_cross_entropy", help="cross_entropy, weighted_cross_entropy, or focal"),
    focal_gamma: float = typer.Option(2.0, min=0.01),
    label_smoothing: float = typer.Option(0.0, min=0.0, max=0.99),
    class_balanced_sampling: bool = typer.Option(False, "--class-balanced-sampling/--no-class-balanced-sampling"),
    pretrained: bool = typer.Option(False, "--pretrained/--no-pretrained", help="Initialize from timm's pretrained weights; may download weights"),
    scheduler: str = typer.Option("none", help="Learning-rate schedule: none, cosine, or plateau"),
    gradient_accumulation_steps: int = typer.Option(1, min=1, help="Microbatches per optimizer update"),
    mixed_precision: bool = typer.Option(False, "--mixed-precision/--no-mixed-precision", help="Enable CUDA float16 autocast and gradient scaling"),
    resume_from: Path | None = typer.Option(None, help="Resume from a matching latest-checkpoint.pt"),
    augmentation: str = typer.Option("none", help="Training-only ablation: none, intensity, speckle, rot90, translate, or context_mask"),
):
    """Train a closed-set image classifier and evaluate on its held-out test partition."""
    from .training import train_classifier
    try:
        result=train_classifier(manifest,split_manifest,processed_dir,output_root,label=label,architecture=architecture,input_size=input_size,epochs=epochs,batch_size=batch_size,learning_rate=learning_rate,min_class_support=min_class_support,patience=patience,seed=seed,device=device,cpu_threads=cpu_threads,loss_type=loss_type,focal_gamma=focal_gamma,label_smoothing=label_smoothing,class_balanced_sampling=class_balanced_sampling,pretrained=pretrained,scheduler=scheduler,gradient_accumulation_steps=gradient_accumulation_steps,mixed_precision=mixed_precision,resume_from=resume_from,augmentation=augmentation)
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Experiment:[/green] {output_root/result['run_id']}")
    print(f"[green]Held-out test metrics:[/green] {json.dumps(result['metrics']['test'],sort_keys=True)}")


@app.command("train-hierarchical")
def train_hierarchical_command(
    manifest: Path = Path("data/manifests/samples.parquet"),
    split_manifest: Path = Path("data/splits/connected-vessel-duplicate-v2-seed-42.parquet"),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output_root: Path = Path("artifacts/models"),
    architecture: str = typer.Option("resnet18", help="A timm architecture name or sar_small_cnn"),
    input_size: int = typer.Option(224),
    epochs: int = typer.Option(20),
    batch_size: int = typer.Option(16),
    learning_rate: float = typer.Option(0.0003),
    min_class_support: int = typer.Option(2),
    patience: int = typer.Option(5),
    seed: int = typer.Option(42),
    device: str = typer.Option("auto", help="auto, cpu, cuda, or mps"),
    cpu_threads: int = typer.Option(1),
    pretrained: bool = typer.Option(False,"--pretrained/--no-pretrained",help="Initialize the encoder from timm pretrained weights; may download weights"),
    scheduler: str = typer.Option("none",help="Learning-rate schedule: none, cosine, or plateau"),
    gradient_accumulation_steps: int = typer.Option(1,min=1,help="Microbatches per optimizer update"),
    mixed_precision: bool = typer.Option(False,"--mixed-precision/--no-mixed-precision",help="Enable CUDA float16 autocast and gradient scaling"),
    resume_from: Path | None = typer.Option(None,help="Resume from a matching latest-checkpoint.pt"),
    augmentation: str = typer.Option("none",help="Training-only ablation: none, intensity, speckle, rot90, translate, or context_mask"),
    min_subcategory_confidence: float = typer.Option(0.5,min=0.0,max=1.0,help="Return a category-only result below this calibrated parent-conditional child confidence"),
):
    """Train object, primary-category, and parent-linked subcategory heads."""
    from .hierarchical_training import train_hierarchical
    try:
        result=train_hierarchical(manifest,split_manifest,processed_dir,output_root,architecture=architecture,input_size=input_size,epochs=epochs,batch_size=batch_size,learning_rate=learning_rate,min_class_support=min_class_support,patience=patience,seed=seed,device=device,cpu_threads=cpu_threads,pretrained=pretrained,scheduler=scheduler,gradient_accumulation_steps=gradient_accumulation_steps,mixed_precision=mixed_precision,resume_from=resume_from,augmentation=augmentation,min_subcategory_confidence=min_subcategory_confidence)
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Hierarchical experiment:[/green] {output_root/result['run_id']}")
    print(f"[green]Held-out test metrics:[/green] {json.dumps(result['metrics']['test'],sort_keys=True)}")


@app.command("train-classical")
def train_classical_command(
    manifest: Path = Path("data/manifests/samples.parquet"),
    split_manifest: Path = Path("data/splits/connected-vessel-duplicate-v2-seed-42.parquet"),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output_root: Path = Path("artifacts/models"),
    label: str = typer.Option("category_id", help="category_id or subcategory_id"),
    min_class_support: int = typer.Option(2, min=1),
    seed: int = typer.Option(42),
):
    """Train a non-neural baseline from normalized intensity and spatial features."""
    from .classical import train_classical_baseline
    try:
        report = train_classical_baseline(manifest, split_manifest, processed_dir, output_root, label=label, min_class_support=min_class_support, seed=seed)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Classical experiment:[/green] {output_root / report['run_id']}")
    print(f"[green]Held-out test metrics:[/green] {json.dumps(report['metrics']['test'], sort_keys=True)}")


@app.command("export-model")
def export_model_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    open_set_method: str = typer.Option("max_softmax",help="API rejection score: max_softmax, max_logit, entropy, or energy"),
):
    """Export a trained flat or hierarchical model to parity-checked ONNX."""
    from .export import export_flat_model, export_hierarchical_model
    try:
        report_path=run_dir/"metrics.json"
        if not report_path.is_file(): raise FileNotFoundError("Run directory must contain metrics.json")
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("task")=="hierarchical-object-category-subcategory-classification":
            if open_set_method!="max_softmax": raise ValueError("Hierarchical export does not yet deploy open-set scoring")
            contract=export_hierarchical_model(run_dir)
        else:
            contract=export_flat_model(run_dir,open_set_method=open_set_method)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]ONNX model:[/green] {run_dir / 'model.onnx'}")
    print(f"[green]Contract:[/green] {run_dir / 'model-contract.json'}")
    print(f"[green]Parity max absolute error:[/green] {contract['parity']['max_absolute_error']:.3g}")


@app.command()
def evaluate(run_dir: Path = typer.Argument(...,exists=True,file_okay=False)):
    """Validate and display the held-out metrics already produced by training."""
    report_path=run_dir/"metrics.json"
    if not report_path.is_file(): raise typer.BadParameter("Run directory does not contain metrics.json")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("task") or "test" not in report.get("metrics",{}):
        raise typer.BadParameter("Experiment report does not contain held-out test evaluation")
    prediction_path=run_dir/"test_predictions.npz"
    if not prediction_path.is_file(): raise typer.BadParameter("Sample-indexed test predictions are missing")
    import numpy as np
    with np.load(prediction_path,allow_pickle=False) as predictions:
        sample_ids=predictions["sample_ids"] if "sample_ids" in predictions.files else None
        if sample_ids is None or len(sample_ids)!=report.get("partition_samples",{}).get("test"):
            raise typer.BadParameter("Test prediction rows do not match the report's held-out sample count")
    print(json.dumps({"run_id":report.get("run_id"),"split_protocol":report.get("split_protocol"),"test":report["metrics"]["test"],"test_calibrated":report["metrics"].get("test_calibrated"),"prediction_samples":len(sample_ids)},indent=2))


@app.command("evaluate-openset")
def evaluate_open_set(run_dir: Path = typer.Argument(...,exists=True,file_okay=False)):
    """Display validation-selected open-set methods and their held-out results."""
    report_path=run_dir/"metrics.json"
    if not report_path.is_file(): raise typer.BadParameter("Run directory does not contain metrics.json")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    open_set=report.get("metrics",{}).get("open_set")
    if not open_set: raise typer.BadParameter("This experiment has no unknown-category-heldout-v1 evaluation")
    score_path=run_dir/"open_set_predictions.npz"
    validation_path=run_dir/"open_set_validation.json"
    if not score_path.is_file() or not validation_path.is_file(): raise typer.BadParameter("Open-set score artifacts are incomplete")
    print(json.dumps({"run_id":report.get("run_id"),"protocol":open_set["protocol"],"unknown_validation_categories":open_set["unknown_validation_categories"],"unknown_test_categories":open_set["unknown_test_categories"],"methods":open_set["methods"]},indent=2))


@app.command()
def calibrate(run_dir: Path = typer.Argument(...,exists=True,file_okay=False)):
    """Refit flat-model temperature from saved calibration-partition logits."""
    report_path=run_dir/"metrics.json"; calibration_path=run_dir/"calibration_predictions.npz"
    if not report_path.is_file() or not calibration_path.is_file():
        raise typer.BadParameter("Flat calibration requires metrics.json and calibration_predictions.npz from training")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("task")=="hierarchical-object-category-subcategory-classification":
        raise typer.BadParameter("Hierarchical head temperatures are fitted during training; separate recalibration is not yet supported")
    import numpy as np
    from .calibration import calibration_metrics,fit_temperature
    with np.load(calibration_path,allow_pickle=False) as saved:
        targets=saved["targets"].astype(np.int64); logits=saved["logits"].astype(np.float64)
    if not len(targets): raise typer.BadParameter("Calibration partition contains no eligible predictions")
    temperature,fit=fit_temperature(logits,targets)
    current=report.setdefault("metrics",{}).setdefault("calibration",{})
    current.update({"fit":fit,"temperature":temperature,"calibrated":calibration_metrics(logits,targets,temperature=temperature)})
    test_path=run_dir/"test_predictions.npz"
    with np.load(test_path,allow_pickle=False) as test:
        test_targets=test["targets"].astype(np.int64); test_logits=test["logits"].astype(np.float64)
    report["metrics"]["test_calibrated"]=calibration_metrics(test_logits,test_targets,temperature=temperature)
    report.setdefault("calibration_history",[]).append({"temperature":temperature,"fit":fit,"partition":"calibration","source_artifact":calibration_path.name})
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    tracking=report.get("tracking",{}); tracking_run=tracking.get("run_id")
    if tracking_run:
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///./mlflow.db")
            client=MlflowClient()
            client.set_metric(tracking_run,"calibration.temperature",float(temperature))
            for key,value in report["metrics"]["test_calibrated"].items():
                if isinstance(value,(int,float)): client.set_metric(tracking_run,f"test_calibrated.{key}",float(value))
            tracking["calibration_update_status"]="updated"
        except Exception as exc:
            tracking["calibration_update_status"]="unavailable"
            tracking["calibration_update_reason"]=str(exc)
        report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    contract_path=run_dir/"model-contract.json"
    if contract_path.is_file():
        contract=json.loads(contract_path.read_text(encoding="utf-8"))
        method=(contract.get("open_set") or {}).get("method","max_softmax")
        from .export import export_flat_model
        export_flat_model(run_dir,open_set_method=method)
    print(json.dumps({"run_id":report.get("run_id"),"temperature":temperature,"fit":fit,"test_calibrated":report["metrics"]["test_calibrated"]},indent=2))


@app.command("publish-artifacts")
def publish_artifacts(run_dir: Path = typer.Argument(...,exists=True,file_okay=False),output: Path = Path("artifacts/releases")):
    """Create a local, metadata-only ZIP bundle for review before redistribution."""
    import zipfile
    run_dir=run_dir.resolve(); report_path=run_dir/"metrics.json"
    if not report_path.is_file(): raise typer.BadParameter("Run directory does not contain metrics.json")
    allowed=("metrics.json","MODEL_CARD.md","model-card.md","model-contract.json")
    included=[name for name in allowed if (run_dir/name).is_file()]
    if not included: raise typer.BadParameter("No reviewable metadata artifacts were found")
    output.mkdir(parents=True,exist_ok=True)
    bundle=output/f"{run_dir.name}-metadata.zip"
    if bundle.exists(): raise typer.BadParameter(f"Bundle already exists: {bundle}; choose a different output path")
    inventory={name:digest_file(run_dir/name) for name in included}
    with zipfile.ZipFile(bundle,"x",compression=zipfile.ZIP_DEFLATED) as archive:
        for name in included: archive.write(run_dir/name,name)
        archive.writestr("ARTIFACTS.json",json.dumps({"schema_version":"1.0.0","run_id":run_dir.name,"files":inventory,"contents":"Metadata only; model weights, prediction arrays, source imagery, and dataset files are excluded."},indent=2)+"\n")
    print(f"[green]Created metadata bundle:[/green] {bundle}")


@app.command()
def research(artifacts_root: Path = Path("artifacts/models"),output: Path = Path("artifacts/research/research-index.json")):
    """Index completed experiment reports without creating or filling missing results."""
    runs=[]
    for report_path in sorted(artifacts_root.glob("*/metrics.json")):
        try: report=json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError): continue
        if not report.get("run_id") or "metrics" not in report: continue
        runs.append({"run_id":report["run_id"],"task":report.get("task"),"architecture":report.get("architecture"),"split_protocol":report.get("split_protocol"),"seed":report.get("seed"),"metrics":report["metrics"],"report_path":report_path.parent.as_posix()})
    index={"schema_version":"1.0.0","experiment_count":len(runs),"source":"local experiment reports","experiments":runs}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(index,indent=2),encoding="utf-8")
    print(f"[green]Research index:[/green] {output} ({len(runs)} recorded experiment(s))")


@app.command("benchmark-runs")
def benchmark_runs_command(
    run_dirs: list[Path] = typer.Argument(..., exists=True, file_okay=False),
    manifest: Path = Path("data/manifests/samples.parquet"),
    output: Path = Path("artifacts/reports/model-benchmark.json"),
    bootstrap_replicates: int = typer.Option(2000, min=100),
    seed: int = 42,
):
    """Summarize matched category predictions across model seeds and vessel groups."""
    from .benchmark import benchmark_runs
    try:
        report = benchmark_runs(run_dirs, manifest, output, bootstrap_replicates=bootstrap_replicates, seed=seed)
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Benchmark report:[/green] {output} ({len(report['configurations'])} configuration(s))")


@app.command("embeddings")
def embeddings_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    manifest: Path = Path("data/manifests/samples.parquet"),
    split_manifest: Path = Path("data/splits/connected-vessel-duplicate-v2-seed-42.parquet"),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output: Path = Path("artifacts/embeddings"),
    batch_size: int = 32,
    device: str = "cpu",
    projection: list[str] = typer.Option(["pca"], "--projection", help="Projection to fit; repeat for pca, umap, or tsne"),
    tsne_max_samples: int = typer.Option(5000, min=3, max=20000),
):
    """Extract flat model embeddings and selected PCA, UMAP, or t-SNE projections."""
    from .research import extract_embeddings
    report=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))
    destination=output/report["run_id"]
    try:
        artifact=extract_embeddings(run_dir,manifest,split_manifest,processed_dir,destination,batch_size=batch_size,device=device,projections=tuple(projection),tsne_max_samples=tsne_max_samples)
    except (ValueError,FileNotFoundError,RuntimeError,ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Embeddings:[/green] {destination/'embeddings.npz'} ({artifact['sample_count']} samples; {artifact['embedding_dimensions']} dimensions)")


@app.command("profile-model")
def profile_model_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output: Path | None = None,
    sample_count: int = typer.Option(32, min=1, help="Held-out test samples to load as profiling inputs"),
    batch_size: int = typer.Option(1, min=1),
    warmup: int = typer.Option(10, min=0),
    iterations: int = typer.Option(50, min=1),
    device: str = typer.Option("auto", help="auto, cpu, cuda, or mps"),
):
    """Measure model inference cost on actual held-out normalized SAR chips."""
    from .research import profile_model
    try:
        run_id=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))["run_id"]
        destination=output or Path("artifacts/reports/profiling")/f"{run_id}.json"
        result=profile_model(run_dir,processed_dir,destination,sample_count=sample_count,batch_size=batch_size,warmup=warmup,iterations=iterations,device=device)
    except (ValueError,FileNotFoundError,RuntimeError,ImportError,KeyError,json.JSONDecodeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Inference profile:[/green] {destination} ({result['latency_seconds']['median'] * 1000:.2f} ms median per batch)")


@app.command("evaluate-few-shot")
def evaluate_few_shot_command(
    embeddings: Path,
    output: Path | None = None,
    n_way: int = 5,
    k_shot: int = 1,
    episodes: int = 500,
    seed: int = 42,
    metric: str = typer.Option("cosine", help="cosine or euclidean"),
):
    """Evaluate group-disjoint prototype episodes using saved model embeddings."""
    from .research import evaluate_few_shot
    try:
        result=evaluate_few_shot(embeddings,n_way=n_way,k_shot=k_shot,episodes=episodes,seed=seed,metric=metric)
    except (ValueError,FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output is None:
        try: run_id=json.loads((embeddings.parent/"embeddings.json").read_text(encoding="utf-8"))["run_id"]
        except (FileNotFoundError,KeyError,json.JSONDecodeError): run_id=embeddings.stem
        output=Path("artifacts/reports/few-shot")/f"{run_id}-n{n_way}-k{k_shot}-{metric}.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"[green]Few-shot report:[/green] {output} (mean episode macro accuracy {result['episode_macro_accuracy_mean']:.3f})")


@app.command("analyze-conditions")
def analyze_conditions_command(
    manifest: Path = Path("data/manifests/samples.parquet"),
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    output: Path | None = None,
    processed_dir: Path | None = None,
    bins: int = 4,
    bootstrap_replicates: int = 500,
    seed: int = 42,
):
    """Summarize real held-out accuracy across available acquisition conditions."""
    from .research import analyze_conditions
    try:
        if output is None:
            run_id=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))["run_id"]
            output=Path("artifacts/reports/conditions")/f"{run_id}.json"
        result=analyze_conditions(manifest,run_dir,output,processed_dir=processed_dir,bins=bins,bootstrap_replicates=bootstrap_replicates,seed=seed)
    except (ValueError,FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Condition report:[/green] {output} ({result['sample_count']} held-out predictions)")


@app.command("explain")
def explain_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    sample_id: str = typer.Argument(...),
    processed_dir: Path = Path("data/processed/fusar-v1"),
    output: Path = Path("artifacts/explanations"),
    method: str = typer.Option("integrated_gradients", help="integrated_gradients, occlusion, grad_cam, or grad_cam_pp (convolutional models)"),
    target_class_id: int | None = None,
    steps: int = 48,
    occlusion_size: int = 24,
    occlusion_stride: int = 12,
    manifest: Path | None = Path("data/manifests/samples.parquet"),
    device: str = "cpu",
):
    """Write a signed attribution map for one processed SAR sample."""
    from .explain import explain_sample
    try:
        output=output/run_dir.name
        metadata=explain_sample(run_dir,sample_id,processed_dir,output,method=method,target_class_id=target_class_id,steps=steps,occlusion_size=occlusion_size,occlusion_stride=occlusion_stride,device=device,manifest_path=manifest)
    except (ValueError,FileNotFoundError,RuntimeError,ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Explanation:[/green] {output/metadata['artifact']}")


@app.command("model-card")
def model_card_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    output: Path | None = None,
):
    """Write a model card from recorded experiment metrics and provenance."""
    from .model_card import generate_model_card
    try:
        destination=generate_model_card(run_dir,output)
    except (ValueError,FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(f"[green]Model card:[/green] {destination}")


@app.command("analyze-long-tail")
def analyze_long_tail_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    output: Path | None = None,
):
    """Report held-out class performance by training vessel-support tertile."""
    from .research import analyze_long_tail
    try:
        result=analyze_long_tail(run_dir)
    except (ValueError,FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output is None:
        output=Path("artifacts/reports/long-tail")/f"{result['run_id']}.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"[green]Long-tail report:[/green] {output}")


@app.command("audit-duplicates")
def audit_duplicates_command(
    manifest: Path = Path("data/manifests/samples.parquet"),
    source: Path = Path("data/raw"),
    output: Path = Path("data/manifests/near-duplicate-candidates.csv"),
    threshold: int = typer.Option(6, min=0, max=16, help="Maximum 64-bit difference-hash distance; candidates require manual review."),
    max_candidates: int = typer.Option(1_000_000, min=1, help="Maximum candidate pairs to write before stopping safely."),
):
    """Find visual near-duplicate candidates for manual leakage review."""
    if not manifest.is_file():
        raise typer.BadParameter("Run ingest first")
    if not source.is_dir():
        raise typer.BadParameter(f"Image source directory not found: {source}")
    from .duplicates import write_candidate_pairs
    try:
        report = write_candidate_pairs(pl.read_parquet(manifest).to_dicts(), source.resolve(), output, threshold=threshold, max_candidates=max_candidates)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    report["manifest_sha256"] = digest_file(manifest)
    report["method"] = "single-band 64-bit difference hash after per-chip 1st-99th percentile display scaling"
    report["interpretation"] = "Visual candidates are not confirmed duplicates. Review source imagery and mark only verified pairs in the CSV verified column."
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[yellow]Review required:[/yellow] {report['candidate_pairs']} candidate pairs in {output}")


@app.command()
def split(
    manifest: Path = Path("data/manifests/samples.parquet"),
    seed: int = 42,
    verified_near_duplicates: Path | None = typer.Option(None, help="Reviewed candidate CSV; only rows with verified=true are joined into leakage groups."),
):
    """Create immutable, connected-group splits for known vessels and duplicates."""
    if not manifest.exists(): raise typer.BadParameter("Run ingest first")
    df=pl.read_parquet(manifest)
    records=df.to_dicts()
    # Connected components join samples that share a verified vessel or exact image
    # checksum. This prevents a duplicate chip from crossing even if MMSI differs.
    parents=list(range(len(records)))
    def find(index: int) -> int:
        while parents[index] != index:
            parents[index]=parents[parents[index]]
            index=parents[index]
        return index
    def union(left: int, right: int) -> None:
        a,b=find(left),find(right)
        if a != b: parents[max(a,b)]=min(a,b)
    first_by_key: dict[str,int]={}
    for i,row in enumerate(records):
        keys=[]
        if row.get("vessel_group_id"):
            keys.append("vessel:"+str(row["vessel_group_id"]))
        if row.get("image_checksum"):
            keys.append("image:"+str(row["image_checksum"]))
        for key in keys:
            if key in first_by_key: union(i,first_by_key[key])
            else: first_by_key[key]=i
    verified_links = 0
    if verified_near_duplicates is not None:
        if not verified_near_duplicates.is_file():
            raise typer.BadParameter(f"Verified duplicate review file not found: {verified_near_duplicates}")
        by_sample = {str(row["sample_id"]): index for index, row in enumerate(records)}
        try:
            with verified_near_duplicates.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                required = {"sample_id_a", "sample_id_b", "verified"}
                if not reader.fieldnames or not required.issubset(reader.fieldnames):
                    raise ValueError("Review CSV must contain sample_id_a, sample_id_b, and verified columns")
                seen_links: set[tuple[str, str]] = set()
                for row in reader:
                    if str(row.get("verified", "")).strip().lower() not in {"true", "yes", "1", "verified"}:
                        continue
                    left, right = str(row.get("sample_id_a", "")).strip(), str(row.get("sample_id_b", "")).strip()
                    if not left or not right or left == right or left not in by_sample or right not in by_sample:
                        raise ValueError("Verified links must reference two distinct sample IDs in the manifest")
                    pair = tuple(sorted((left, right)))
                    if pair in seen_links:
                        raise ValueError("Verified duplicate links contain a repeated pair")
                    seen_links.add(pair)
                    union(by_sample[left], by_sample[right])
                    verified_links += 1
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            raise typer.BadParameter(f"Invalid verified duplicate review file: {exc}") from exc
    components: dict[int,list[int]]={}
    for i in range(len(records)): components.setdefault(find(i),[]).append(i)
    grouped={}
    unassigned=[]
    for indices in components.values():
        has_identity=any(records[i].get("vessel_group_id") for i in indices)
        has_nonship=any(not records[i].get("is_ship") for i in indices)
        if not has_identity and not has_nonship:
            unassigned.extend(indices)
            continue
        component_id=hashlib.sha256("\n".join(sorted(str(records[i]["sample_id"]) for i in indices)).encode()).hexdigest()
        grouped[component_id]=indices
    if len(grouped)<4:
        raise typer.BadParameter("At least four independent verified vessel/duplicate groups are needed to create train, validation, calibration, and test partitions.")
    ordered=sorted(grouped, key=lambda g:hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    n=len(ordered)
    train_end=min(n-3,max(1,int(n*.65)))
    validation_end=train_end+min(n-train_end-2,max(1,int(n*.15)))
    calibration_end=validation_end+min(n-validation_end-1,max(1,int(n*.10)))
    assignment={g:("train" if i<train_end else "validation" if i<validation_end else "calibration" if i<calibration_end else "test") for i,g in enumerate(ordered)}
    split_by_sample={}
    for group,indices in grouped.items():
        for i in indices: split_by_sample[i]=assignment[group]
    split_rows=[]
    for i,row in enumerate(records):
        if i in split_by_sample:
            split_rows.append({"sample_id":row["sample_id"],"split_id":split_by_sample[i],"is_ship":row.get("is_ship"),"category_id":row.get("category_id"),"subcategory_id":row.get("subcategory_id")})
    split_dir=Path("data/splits"); split_dir.mkdir(parents=True,exist_ok=True)
    stem=f"connected-vessel-duplicate-v2-seed-{seed}"
    split_path=split_dir/f"{stem}.parquet"
    report_path=split_dir/f"{stem}.json"
    if split_path.exists() or report_path.exists():
        raise typer.BadParameter(f"Immutable split already exists: {split_path}; choose another seed or output a new protocol version.")
    pl.DataFrame(split_rows).write_parquet(split_path)
    partition_names=("train","validation","calibration","test")
    partition_counts={name:sum(row["split_id"]==name for row in split_rows) for name in partition_names}
    group_counts={name:sum(value==name for value in assignment.values()) for name in partition_names}
    category_coverage={}
    for name in partition_counts:
        category_coverage[name]={}
        for row in split_rows:
            label=row.get("category_id")
            if row["split_id"]==name and label is not None:
                category_coverage[name][str(label)]=category_coverage[name].get(str(label),0)+1
    report={"schema_version":"2.1.0","protocol":"connected-vessel-duplicate-v2","seed":seed,"manifest_sha256":digest_file(manifest),"verified_near_duplicate_links_sha256":digest_file(verified_near_duplicates) if verified_near_duplicates is not None else None,"verified_near_duplicate_pair_count":verified_links,"manifest_sample_count":len(records),"assigned_sample_count":len(split_rows),"group_count":n,"group_counts":group_counts,"sample_counts":partition_counts,"category_sample_counts":category_coverage,"unassigned_samples":len(unassigned),"target_ratios":{"train":0.65,"validation":0.15,"calibration":0.10,"test":0.10},"assignment_artifact":str(split_path),"note":"Components join shared pseudonymous vessel IDs, exact image checksums, and only manually verified near-duplicate links supplied with --verified-near-duplicates. Visual candidates are never joined automatically. Unidentified ship-only components stay unassigned. Source scenes are unavailable and scene isolation is not claimed. Assignment is group-disjoint but not class-stratified. The calibration partition is separate from the early-stopping validation partition."}
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_public_split_index(manifest,split_path,split_rows,report)
    print(f"[green]Created immutable split:[/green] {split_path}; report {report_path}")


@app.command("split-random")
def split_random(manifest: Path = Path("data/manifests/samples.parquet"), seed: int = 42):
    """Create the sample-level stratified comparison baseline (leakage-prone)."""
    if not manifest.is_file():
        raise typer.BadParameter("Run ingest first")
    frame=pl.read_parquet(manifest)
    required={"sample_id","is_ship","category_id","subcategory_id","image_checksum","vessel_group_id"}
    if missing:=required-set(frame.columns):
        raise typer.BadParameter(f"Manifest missing split fields: {sorted(missing)}")
    if frame["sample_id"].n_unique()!=frame.height:
        raise typer.BadParameter("Sample manifest must have unique sample_id values")
    records=frame.to_dicts()
    if len(records)<4:
        raise typer.BadParameter("At least four samples are required for train, validation, calibration, and test")
    ratios={"train":0.65,"validation":0.15,"calibration":0.10,"test":0.10}
    names=list(ratios)
    rng=np.random.default_rng(seed)

    def counts_for(size: int, *, require_all: bool) -> list[int]:
        exact=np.asarray([ratios[name]*size for name in names],dtype=np.float64)
        counts=np.floor(exact).astype(int)
        for index in np.argsort(-(exact-counts))[:size-int(counts.sum())]:
            counts[index]+=1
        if require_all:
            for index in np.flatnonzero(counts==0):
                donor=int(np.argmax(counts))
                counts[donor]-=1
                counts[index]+=1
        return counts.tolist()

    strata: dict[tuple[Any,...],list[int]]={}
    for index,row in enumerate(records):
        key=(row.get("is_ship"),row.get("category_id") if row.get("is_ship") else None)
        strata.setdefault(key,[]).append(index)
    assignment: dict[int,str]={}
    rare_indices=[]
    for indices in strata.values():
        if len(indices)<4:
            rare_indices.extend(indices)
            continue
        shuffled=np.asarray(indices,dtype=np.int64)[rng.permutation(len(indices))]
        offset=0
        for name,count in zip(names,counts_for(len(indices),require_all=True)):
            assignment.update((int(index),name) for index in shuffled[offset:offset+count])
            offset+=count
    if rare_indices:
        shuffled=np.asarray(rare_indices,dtype=np.int64)[rng.permutation(len(rare_indices))]
        offset=0
        cover_partitions=len(set(assignment.values()))==len(names)
        for name,count in zip(names,counts_for(len(rare_indices),require_all=not cover_partitions and len(rare_indices)>=4)):
            assignment.update((int(index),name) for index in shuffled[offset:offset+count])
            offset+=count
    if set(assignment.values())!=set(names):
        raise typer.BadParameter("Sample counts are too small to populate all four partitions")
    split_rows=[{"sample_id":row["sample_id"],"split_id":assignment[index],"is_ship":row.get("is_ship"),"category_id":row.get("category_id"),"subcategory_id":row.get("subcategory_id")} for index,row in enumerate(records)]
    split_dir=Path("data/splits"); split_dir.mkdir(parents=True,exist_ok=True)
    stem=f"random-stratified-v1-seed-{seed}"
    split_path=split_dir/f"{stem}.parquet"; report_path=split_dir/f"{stem}.json"
    if split_path.exists() or report_path.exists():
        raise typer.BadParameter(f"Immutable split already exists: {split_path}; choose another seed.")
    pl.DataFrame(split_rows).write_parquet(split_path)
    sample_counts={name:sum(row["split_id"]==name for row in split_rows) for name in names}
    category_counts={name:{} for name in names}
    for row in split_rows:
        if row["is_ship"] and row["category_id"] is not None:
            bucket=category_counts[row["split_id"]]
            label=str(row["category_id"])
            bucket[label]=bucket.get(label,0)+1
    leakage={}
    for field in ("vessel_group_id","image_checksum"):
        by_value: dict[str,set[str]]={}
        for index,row in enumerate(records):
            value=row.get(field)
            if value is not None:
                by_value.setdefault(str(value),set()).add(assignment[index])
        leakage[field]={"values_spanning_partitions":sum(len(partitions)>1 for partitions in by_value.values())}
    report={"schema_version":"1.0.0","protocol":"random-stratified-v1","seed":seed,"manifest_sha256":digest_file(manifest),"manifest_sample_count":len(records),"assigned_sample_count":len(split_rows),"sample_counts":sample_counts,"category_sample_counts":category_counts,"target_ratios":ratios,"rare_strata_sample_count":len(rare_indices),"observed_identity_overlap":leakage,"group_disjoint":False,"scene_disjoint":False,"assignment_artifact":str(split_path),"limitations":["Samples are assigned independently; known vessels and exact duplicate images may cross partitions.","Use connected-vessel-duplicate-v2 for leakage-resistant evaluation.","Strata with fewer than four samples are assigned through a pooled sample-level shuffle; their class coverage is not guaranteed.","No scene-held-out claim is made."]}
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_public_split_index(manifest,split_path,split_rows,report)
    print(f"[yellow]Created leakage-prone random baseline:[/yellow] {split_path}; report {report_path}")


@app.command("split-open-set")
def split_open_set(
    manifest: Path = Path("data/manifests/samples.parquet"),
    unknown_validation_category: list[int] = typer.Option(..., "--unknown-validation-category", help="Unknown validation class; repeat for multiple classes"),
    unknown_test_category: list[int] = typer.Option(..., "--unknown-test-category", help="Disjoint unknown test class; repeat for multiple classes"),
    seed: int = 42,
):
    """Create group-disjoint known/unknown-category validation and test partitions."""
    if not manifest.is_file():
        raise typer.BadParameter("Run ingest first")
    validation_categories=sorted(set(unknown_validation_category))
    test_categories=sorted(set(unknown_test_category))
    withheld=sorted(set(validation_categories)|set(test_categories))
    if not validation_categories or not test_categories:
        raise typer.BadParameter("At least one disjoint category is required for each unknown validation and unknown test partition")
    if set(validation_categories)&set(test_categories):
        raise typer.BadParameter("Unknown validation categories and unknown test categories must be disjoint")
    frame=pl.read_parquet(manifest)
    records=frame.to_dicts()
    required={"sample_id","is_ship","category_id","subcategory_id","vessel_group_id","image_checksum"}
    if missing:=required-set(frame.columns):
        raise typer.BadParameter(f"Manifest missing split fields: {sorted(missing)}")
    parents=list(range(len(records)))
    def find(index: int) -> int:
        if parents[index]!=index: parents[index]=find(parents[index])
        return parents[index]
    def union(a: int,b: int) -> None:
        left,right=find(a),find(b)
        if left!=right: parents[max(left,right)]=min(left,right)
    first_by_key: dict[str,int]={}
    for index,row in enumerate(records):
        keys=[]
        if row.get("vessel_group_id"): keys.append("vessel:"+str(row["vessel_group_id"]))
        if row.get("image_checksum"): keys.append("image:"+str(row["image_checksum"]))
        for key in keys:
            if key in first_by_key: union(index,first_by_key[key])
            else: first_by_key[key]=index
    components: dict[int,list[int]]={}
    for index in range(len(records)): components.setdefault(find(index),[]).append(index)
    known_groups: dict[str,list[int]]={}
    unknown_groups: dict[str,list[int]]={}
    unassigned=[]
    for indices in components.values():
        has_vessel=any(records[i].get("vessel_group_id") for i in indices)
        has_nonship=any(records[i].get("is_ship") is False for i in indices)
        if not has_vessel and not has_nonship:
            unassigned.extend(indices)
            continue
        group_id=hashlib.sha256("\n".join(sorted(str(records[i]["sample_id"]) for i in indices)).encode()).hexdigest()
        categories={int(records[i]["category_id"]) for i in indices if records[i].get("is_ship") and records[i].get("category_id") is not None}
        if categories.intersection(withheld) and categories-set(withheld):
            raise typer.BadParameter(f"Connected vessel/duplicate group mixes held-out and known categories {sorted(categories)}; cannot create a valid unknown-category split")
        if categories.intersection(validation_categories) and categories.intersection(test_categories):
            raise typer.BadParameter("A connected vessel/duplicate group links unknown-validation and unknown-test categories; choose a different class protocol")
        if categories.intersection(withheld): unknown_groups[group_id]=indices
        else: known_groups[group_id]=indices
    available=sorted({int(row["category_id"]) for row in records if row.get("is_ship") and row.get("category_id") is not None})
    missing_categories=set(withheld)-set(available)
    if missing_categories:
        raise typer.BadParameter(f"Unknown categories absent from manifest: {sorted(missing_categories)}")
    groups_by_category={category:{group for group,indices in unknown_groups.items() if any(records[i].get("category_id")==category and records[i].get("is_ship") for i in indices)} for category in withheld}
    insufficient={category:len(groups) for category,groups in groups_by_category.items() if len(groups)<1}
    if insufficient:
        raise typer.BadParameter(f"Each held-out category needs a verified vessel group: {insufficient}")
    if len(known_groups)<4:
        raise typer.BadParameter("At least four independent known-category groups are needed for train, validation, calibration, and test")

    unknown_assignment={group:("unknown_validation" if any(group in groups_by_category[category] for category in validation_categories) else "unknown_test") for group in unknown_groups}

    ordered=sorted(known_groups,key=lambda group:hashlib.sha256(f"{seed}:known:{group}".encode()).hexdigest())
    total=len(ordered)
    train_end=min(total-3,max(1,int(total*.65)))
    validation_end=train_end+min(total-train_end-2,max(1,int(total*.15)))
    calibration_end=validation_end+min(total-validation_end-1,max(1,int(total*.10)))
    assignment={group:("train" if index<train_end else "validation" if index<validation_end else "calibration" if index<calibration_end else "test") for index,group in enumerate(ordered)}
    assignment.update(unknown_assignment)
    split_rows=[]
    for group,indices in {**known_groups,**unknown_groups}.items():
        for i in indices:
            row=records[i]
            split_rows.append({"sample_id":row["sample_id"],"split_id":assignment[group],"is_ship":row.get("is_ship"),"category_id":row.get("category_id"),"subcategory_id":row.get("subcategory_id")})
    split_dir=Path("data/splits"); split_dir.mkdir(parents=True,exist_ok=True)
    validation_slug="-".join(map(str,validation_categories)); test_slug="-".join(map(str,test_categories))
    stem=f"unknown-category-v1-val-{validation_slug}-test-{test_slug}-seed-{seed}"
    split_path=split_dir/f"{stem}.parquet"; report_path=split_dir/f"{stem}.json"
    if split_path.exists() or report_path.exists():
        raise typer.BadParameter(f"Immutable open-set split already exists: {split_path}; choose another seed.")
    pl.DataFrame(split_rows).write_parquet(split_path)
    partition_names=("train","validation","calibration","test","unknown_validation","unknown_test")
    sample_counts={name:sum(row["split_id"]==name for row in split_rows) for name in partition_names}
    unknown_category_counts={}
    unknown_group_counts={}
    for partition,categories in (("unknown_validation",validation_categories),("unknown_test",test_categories)):
        unknown_category_counts[partition]={str(category):sum(row["split_id"]==partition and row.get("category_id")==category and row.get("is_ship") for row in split_rows) for category in categories}
        unknown_group_counts[partition]={str(category):len(groups_by_category[category]) for category in categories}
    report={"schema_version":"1.0.0","protocol":"unknown-category-heldout-v1","seed":seed,"manifest_sha256":digest_file(manifest),"manifest_sample_count":len(records),"assigned_sample_count":len(split_rows),"known_categories":sorted(set(available)-set(withheld)),"unknown_validation_categories":validation_categories,"unknown_test_categories":test_categories,"unknown_category_group_counts":unknown_group_counts,"sample_counts":sample_counts,"unknown_category_sample_counts":unknown_category_counts,"unassigned_ship_samples_without_verified_vessel_group":len(unassigned),"target_known_group_ratios":{"train":0.65,"validation":0.15,"calibration":0.10,"test":0.10},"assignment_artifact":str(split_path),"note":"Entire unknown-validation categories and unknown-test categories are disjoint and excluded from known train, validation, calibration, and test. Unknown validation categories select rejection thresholds; different unknown test categories are reserved for final evaluation. Groups join verified vessel IDs and exact image checksums. Unidentified ship-only samples are unassigned; scene isolation is not claimed."}
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_public_split_index(manifest,split_path,split_rows,report)
    print(f"[green]Created immutable open-set split:[/green] {split_path}; report {report_path}")


@app.command()
def taxonomy(
    manifest: Path = Path("data/manifests/samples.parquet"),
    output: Path = Path("data/taxonomy/taxonomy.json"),
    min_samples: int = 1,
    min_vessel_groups: int = 1,
):
    """Build a taxonomy inventory from source filename codes without inventing names."""
    if not manifest.is_file():
        raise typer.BadParameter("Run ingest first")
    if min_samples < 1 or min_vessel_groups < 1:
        raise typer.BadParameter("Eligibility thresholds must be positive")
    frame = pl.read_parquet(manifest)
    required = {"sample_id", "is_ship", "category_id", "subcategory_id", "vessel_group_id"}
    if missing := required - set(frame.columns):
        raise typer.BadParameter(f"Manifest missing taxonomy fields: {sorted(missing)}")
    ships = frame.filter(pl.col("is_ship").fill_null(False))
    def verified_name(rows: pl.DataFrame, column: str) -> tuple[str | None, list[str]]:
        values=sorted({str(value).strip() for value in rows.get_column(column).drop_nulls().to_list() if str(value).strip()}) if column in rows.columns else []
        return (values[0] if len(values)==1 else None), values if len(values)>1 else []
    categories = []
    for category in sorted(ships.get_column("category_id").drop_nulls().unique().to_list()):
        category_rows = ships.filter(pl.col("category_id") == category)
        group_count = category_rows.get_column("vessel_group_id").drop_nulls().n_unique()
        category_name,category_conflicts=verified_name(category_rows,"category_name")
        subcategories = []
        for subcategory in sorted(category_rows.get_column("subcategory_id").drop_nulls().unique().to_list()):
            rows = category_rows.filter(pl.col("subcategory_id") == subcategory)
            samples = rows.height
            groups = rows.get_column("vessel_group_id").drop_nulls().n_unique()
            subcategory_name,subcategory_conflicts=verified_name(rows,"subcategory_name")
            subcategories.append({
                "id": f"fusar:c{int(category):02d}:s{int(subcategory):02d}",
                "source_code": f"C{int(category):02d}S{int(subcategory):02d}",
                "display_name": subcategory_name,
                "parent_id": f"fusar:c{int(category):02d}",
                "depth": 2,
                "sample_count": samples,
                "distinct_vessel_count": groups,
                "training_eligible": samples >= min_samples and groups >= min_vessel_groups,
                "evaluation_eligible": groups >= 2,
                "provenance": "filename code and metadata path" if subcategory_name else "source filename code; metadata name unavailable",
                "mapping_conflicts": subcategory_conflicts,
            })
        categories.append({
            "id": f"fusar:c{int(category):02d}",
            "source_code": f"C{int(category):02d}",
            "display_name": category_name,
            "parent_id": "fusar:ship",
            "depth": 1,
            "sample_count": category_rows.height,
            "distinct_vessel_count": group_count,
            "training_eligible": category_rows.height >= min_samples and group_count >= min_vessel_groups,
            "evaluation_eligible": group_count >= 2,
            "children": subcategories,
            "provenance": "filename code and metadata path" if category_name else "source filename code; metadata name unavailable",
            "mapping_conflicts": category_conflicts,
        })
    result = {
        "schema_version": "1.0.0",
        "dataset_manifest_sha256": digest_file(manifest),
        "source": "FUSAR-Ship filename category/subcategory codes and documented metadata path fields",
        "sample_count": ships.height,
        "unlabeled_ship_samples": ships.filter(pl.col("category_id").is_null()).height,
        "eligibility_thresholds": {"minimum_samples": min_samples, "minimum_distinct_vessels": min_vessel_groups},
        "nodes": [{"id": "fusar:ship", "source_code": None, "display_name": "Ship", "parent_id": "fusar:maritime-object", "depth": 0, "sample_count": ships.height, "children": categories}],
        "limitations": ["Descriptive labels are included only when unambiguous names are available in source metadata paths; unresolved codes are preserved.", "Distinct-vessel counts exclude records without verified MMSI-derived vessel groups.", "Training eligibility is a configurable support screen, not evidence of statistical adequacy."],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[green]Taxonomy inventory:[/green] {output} ({len(categories)} observed category codes)")

if __name__ == "__main__": app()

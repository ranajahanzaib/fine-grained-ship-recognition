import csv
import json
from pathlib import Path
import tifffile
import numpy as np
import pytest
from typer.testing import CliRunner
from sar_platform.cli import app


def test_ingest_builds_manifest_and_preserves_unknowns(tmp_path: Path):
    source=tmp_path/"raw"; source.mkdir(); out=tmp_path/"manifest"
    tifffile.imwrite(source/"Ship_C01S02N0001.tiff",np.ones((8,8),dtype=np.uint16))
    (source/"metadata.csv").write_text("id,mmsi,length,polarMode,path\nShip_C01S02N0001.tiff,123456789,42.5,HH,Cargo\\BulkCarrier\n",encoding="utf-8")
    result=CliRunner().invoke(app,["ingest","--source",str(source),"--output",str(out)])
    assert result.exit_code == 0, result.stdout
    import polars as pl
    row=pl.read_parquet(out/"samples.parquet").row(0,named=True)
    assert row["is_ship"] is True
    assert row["image_width"] == 8 and row["image_height"] == 8
    assert row["vessel_group_id"] and "123456789" not in row["vessel_group_id"]
    assert row["category_name"]=="Cargo" and row["subcategory_name"]=="BulkCarrier"
    assert row["scene_id"] is None and row["range_pixel_spacing_m"] is None
    public_index=(out/"samples.public.json").read_text()
    assert "123456789" not in public_index and row["sample_id"] in public_index
    processed=tmp_path/"processed"
    result=CliRunner().invoke(app,["preprocess","--source",str(source),"--manifest",str(out/"samples.parquet"),"--output",str(processed),"--thumbnail-dir",str(tmp_path/"thumbnails"),"--source-preview-dir",str(tmp_path/"source-previews")])
    assert result.exit_code == 0, result.output
    assert np.load(processed/f"{row['sample_id']}.npy").shape == (8,8)
    assert np.load(processed/f"{row['sample_id']}.mask.npy").all()
    assert (tmp_path/"thumbnails"/f"{row['sample_id']}.png").is_file()
    assert (tmp_path/"source-previews"/f"{row['sample_id']}.png").is_file()


def test_archive_rejects_path_traversal(tmp_path: Path):
    import zipfile
    archive=tmp_path/"bad.zip"
    with zipfile.ZipFile(archive,"w") as zf: zf.writestr("../escape.txt","bad")
    result=CliRunner().invoke(app,["import-archive",str(archive),"--destination",str(tmp_path/"out")])
    assert result.exit_code != 0
    assert not (tmp_path/"escape.txt").exists()


def test_group_split_keeps_vessels_and_duplicates_together(tmp_path: Path, monkeypatch):
    import hashlib
    import json
    import polars as pl
    from sar_platform.cli import app
    monkeypatch.chdir(tmp_path)
    rows=[]
    for i in range(20):
        rows.append({"sample_id":f"{i:024x}","is_ship":True,"vessel_group_id":f"vessel-{i}","image_checksum":f"hash-{i}","category_id":i%3,"subcategory_id":i,"split_id":None})
    rows.extend([
        {"sample_id":f"{20:024x}","is_ship":True,"vessel_group_id":"repeated-vessel","image_checksum":"a","category_id":1,"subcategory_id":2,"split_id":None},
        {"sample_id":f"{21:024x}","is_ship":True,"vessel_group_id":"repeated-vessel","image_checksum":"b","category_id":1,"subcategory_id":2,"split_id":None},
        {"sample_id":f"{22:024x}","is_ship":False,"vessel_group_id":None,"image_checksum":"same-image","category_id":None,"subcategory_id":None,"split_id":None},
        {"sample_id":f"{23:024x}","is_ship":False,"vessel_group_id":None,"image_checksum":"same-image","category_id":None,"subcategory_id":None,"split_id":None},
        {"sample_id":f"{24:024x}","is_ship":True,"vessel_group_id":None,"image_checksum":"unknown-id","category_id":0,"subcategory_id":None,"split_id":None},
    ])
    manifest=tmp_path/"samples.parquet"; pl.DataFrame(rows).write_parquet(manifest)
    result=CliRunner().invoke(app,["split","--manifest",str(manifest),"--seed","7"])
    assert result.exit_code == 0, result.output
    split_path=tmp_path/"data/splits/connected-vessel-duplicate-v2-seed-7.parquet"
    assignments=pl.read_parquet(split_path)
    split_by_id=dict(assignments.select("sample_id","split_id").iter_rows())
    vessel={split_by_id[f"{i:024x}"] for i in (20,21)}
    duplicate={split_by_id[f"{i:024x}"] for i in (22,23)}
    assert len(vessel)==1 and len(duplicate)==1
    assert f"{24:024x}" not in split_by_id
    public_index=json.loads((manifest.parent/"samples.public-splits.json").read_text())
    assert public_index["protocol"]=="connected-vessel-duplicate-v2"
    assert public_index["assignments"]==split_by_id
    assert "vessel_group_id" not in json.dumps(public_index)
    assert "image_checksum" not in json.dumps(public_index)
    immutable_sidecar=json.loads(split_path.with_suffix(".public.json").read_text())
    assert immutable_sidecar["split_sha256"]==hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert immutable_sidecar["assignments"]==public_index["assignments"]
    # Split generation leaves the source manifest unchanged.
    assert pl.read_parquet(manifest)["split_id"].null_count()==len(rows)


def test_random_split_is_stratified_and_reports_identity_leakage(tmp_path: Path,monkeypatch):
    import json
    import polars as pl
    monkeypatch.chdir(tmp_path)
    rows=[]
    for category in (1,2):
        for index in range(4):
            sample_id=f"{category}{index}".encode().hex().ljust(24,"0")
            rows.append({"sample_id":sample_id,"is_ship":True,"category_id":category,"subcategory_id":category*10+index,"image_checksum":"shared-checksum","vessel_group_id":"shared-vessel"})
    manifest=tmp_path/"samples.parquet"; pl.DataFrame(rows).write_parquet(manifest)
    result=CliRunner().invoke(app,["split-random","--manifest",str(manifest),"--seed","13"])
    assert result.exit_code==0,result.output
    artifact=tmp_path/"data/splits/random-stratified-v1-seed-13.parquet"
    assignments=pl.read_parquet(artifact).join(pl.read_parquet(manifest),on="sample_id")
    report=json.loads(artifact.with_suffix(".json").read_text())
    assert set(assignments["split_id"].unique())=={"train","validation","calibration","test"}
    assert report["protocol"]=="random-stratified-v1"
    assert report["group_disjoint"] is False
    assert report["observed_identity_overlap"]["vessel_group_id"]["values_spanning_partitions"]==1
    assert report["observed_identity_overlap"]["image_checksum"]["values_spanning_partitions"]==1
    public_index=json.loads((manifest.parent/"samples.public-splits.json").read_text())
    assert public_index["protocol"]=="random-stratified-v1"
    assert len(public_index["assignments"])==len(rows)
    for partition in ("train","validation","calibration","test"):
        assert set(assignments.filter(pl.col("split_id")==partition)["category_id"].to_list())=={1,2}


def test_unknown_category_split_uses_disjoint_unknown_classes(tmp_path: Path,monkeypatch):
    import json
    import polars as pl
    monkeypatch.chdir(tmp_path)
    rows=[]
    counter=0
    for category,amount in ((0,8),(1,8),(2,2),(3,2)):
        for _ in range(amount):
            sample_id=f"{counter:024x}"; counter+=1
            rows.append({"sample_id":sample_id,"is_ship":True,"category_id":category,"subcategory_id":1,"vessel_group_id":f"vessel-{sample_id}","image_checksum":f"hash-{sample_id}"})
    manifest=tmp_path/"samples.parquet"; pl.DataFrame(rows).write_parquet(manifest)
    result=CliRunner().invoke(app,["split-open-set","--manifest",str(manifest),"--unknown-validation-category","2","--unknown-test-category","3","--seed","5"])
    assert result.exit_code==0,result.output
    split_path=tmp_path/"data/splits/unknown-category-v1-val-2-test-3-seed-5.parquet"
    assignments=pl.read_parquet(split_path).join(pl.read_parquet(manifest),on="sample_id")
    report=json.loads(split_path.with_suffix(".json").read_text())
    assert report["unknown_validation_categories"]==[2]
    assert report["unknown_test_categories"]==[3]
    assert assignments.filter(pl.col("category_id")==2)["split_id"].unique().to_list()==["unknown_validation"]
    assert assignments.filter(pl.col("category_id")==3)["split_id"].unique().to_list()==["unknown_test"]
    assert not assignments.filter(pl.col("split_id").is_in(["train","validation","calibration","test"]) & pl.col("category_id").is_in([2,3])).height
    public_index=json.loads((manifest.parent/"samples.public-splits.json").read_text())
    assert public_index["protocol"]=="unknown-category-heldout-v1"
    assert public_index["assignments"][f"{counter-1:024x}"]=="unknown_test"


def test_open_set_threshold_is_selected_on_validation_classes_only():
    from sar_platform.calibration import open_set_metrics, threshold_from_open_validation
    threshold=threshold_from_open_validation(np.asarray([0.1,0.2,0.3]),np.asarray([0.7,0.8,0.9]))
    assert threshold["validation_balanced_accuracy"]==1.0
    assert threshold["threshold"]>=0.3 and threshold["threshold"]<0.7
    test=open_set_metrics(np.asarray([0.2,0.4]),np.asarray([0.6,0.8]),threshold=threshold["threshold"],known_correct=np.asarray([True,False]))
    assert test["known_false_rejection_rate"]==0.5
    assert test["unknown_rejection_recall"]==1.0
    assert 0<=test["oscr_auc"]<=1
    assert test["oscr_curve"] and test["risk_coverage_curve"]


def test_openmax_fits_training_activation_tails_and_returns_unknown_probability():
    from sar_platform.calibration import fit_openmax_reference, openmax_probabilities
    logits=np.asarray([
        [5.0+offset,0.1] for offset in (-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.5)
    ]+[
        [0.1,5.0+offset] for offset in (-0.5,-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4)
    ],dtype=np.float64)
    targets=np.asarray([0]*10+[1]*10,dtype=np.int64)
    references=fit_openmax_reference(logits,targets,tail_size=5,alpha=2,minimum_correct_support=5)
    probabilities=openmax_probabilities(np.asarray([[5.1,0.1],[0.1,0.1]]),references)
    assert probabilities.shape==(2,3)
    assert np.allclose(probabilities.sum(axis=1),1.0)
    assert np.all(np.isfinite(probabilities))
    assert references["correct_training_support"].tolist()==[10,10]
    assert references["tail_support"].tolist()==[5,5]


def test_openmax_is_unavailable_without_minimum_correct_training_support():
    from sar_platform.calibration import fit_openmax_reference
    with pytest.raises(ValueError,match="correctly classified training samples"):
        fit_openmax_reference(
            np.asarray([[3.0,0.0],[2.0,0.1],[0.0,3.0],[0.1,2.0]]),
            np.asarray([0,0,1,1]),
            minimum_correct_support=5,
        )


def test_flat_training_loss_options_are_finite_and_validate_configuration():
    torch=pytest.importorskip("torch")
    from sar_platform.training import _classification_loss
    logits=torch.tensor([[2.0,0.1],[0.2,1.5]],requires_grad=True)
    targets=torch.tensor([0,1])
    weights=torch.tensor([0.75,1.25])
    for loss_type in ("cross_entropy","weighted_cross_entropy","focal"):
        loss=_classification_loss(logits,targets,loss_type=loss_type,class_weights=weights,focal_gamma=2.0,label_smoothing=0.1)
        assert torch.isfinite(loss)
    with pytest.raises(ValueError,match="loss_type"):
        _classification_loss(logits,targets,loss_type="unsupported",class_weights=weights,focal_gamma=2.0,label_smoothing=0.0)


def test_training_augmentations_are_bounded_finite_and_shape_preserving():
    torch=pytest.importorskip("torch")
    from sar_platform.training import _augment_sar_batch
    values=torch.linspace(0,1,steps=2*32*32).reshape(2,1,32,32)
    for augmentation in ("intensity", "speckle", "rot90", "translate", "context_mask"):
        result=_augment_sar_batch(values,augmentation,torch)
        assert result.shape==values.shape
        assert torch.isfinite(result).all()
        assert result.min()>=0 and result.max()<=1
    with pytest.raises(ValueError,match="augmentation"):
        _augment_sar_batch(values,"flip",torch)


def test_classical_baseline_uses_grouped_train_data_and_writes_provenance(tmp_path: Path, monkeypatch):
    import hashlib
    import json
    import polars as pl
    from sar_platform.classical import train_classical_baseline
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    manifest = tmp_path / "samples.parquet"
    splits = tmp_path / "splits.parquet"
    processed = tmp_path / "processed"
    processed.mkdir()
    rows, split_rows = [], []
    for label in (0, 1):
        for part, count in (("train", 2), ("validation", 1), ("calibration", 1), ("test", 1)):
            for index in range(count):
                sample_id = f"{label}{part}{index}".encode().hex().ljust(24, "0")[:24]
                rows.append({"sample_id": sample_id, "image_checksum": f"checksum-{sample_id}", "vessel_group_id": f"vessel-{sample_id}", "category_id": label})
                split_rows.append({"sample_id": sample_id, "split_id": part})
                rng = np.random.default_rng(label * 100 + index)
                image = rng.random((32, 32), dtype=np.float32)
                if label:
                    image[8:24, 8:24] = 1.0
                np.save(processed / f"{sample_id}.npy", image, allow_pickle=False)
    pl.DataFrame(rows).write_parquet(manifest)
    pl.DataFrame(split_rows).write_parquet(splits)
    (tmp_path / "splits.json").write_text(json.dumps({"protocol": "connected-vessel-duplicate-v2", "seed": 17, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    report = train_classical_baseline(manifest, splits, processed, tmp_path / "runs", min_class_support=2, seed=17)
    run_dir = tmp_path / "runs" / report["run_id"]
    saved = json.loads((run_dir / "metrics.json").read_text())
    with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as prediction_bundle:
        assert len(prediction_bundle["sample_ids"]) == 2
        assert prediction_bundle["probabilities"].shape == (2, 2)
    assert report["task"] == "classical-feature-classification"
    assert report["feature_count"] > 50
    assert saved["provenance"]["split_manifest_sha256"]
    assert (run_dir / "model.joblib").is_file()
    assert saved["metrics"]["test"]["sample_count"] == 2
    from sar_platform.model_card import generate_model_card
    card=generate_model_card(run_dir)
    assert "Model artifact SHA-256" in card.read_text()


def test_taxonomy_inventory_uses_observed_codes_without_guessing_names(tmp_path: Path):
    import json
    import polars as pl
    manifest=tmp_path/"samples.parquet"
    pl.DataFrame([
        {"sample_id":"a","is_ship":True,"category_id":1,"category_name":"Cargo","subcategory_id":2,"subcategory_name":"BulkCarrier","vessel_group_id":"v1"},
        {"sample_id":"b","is_ship":True,"category_id":1,"category_name":"Cargo","subcategory_id":2,"subcategory_name":"BulkCarrier","vessel_group_id":"v2"},
        {"sample_id":"c","is_ship":True,"category_id":2,"category_name":"Fishing","subcategory_id":2,"subcategory_name":"","vessel_group_id":None},
        {"sample_id":"d","is_ship":False,"category_id":None,"category_name":None,"subcategory_id":None,"subcategory_name":None,"vessel_group_id":None},
    ]).write_parquet(manifest)
    output=tmp_path/"taxonomy.json"
    result=CliRunner().invoke(app,["taxonomy","--manifest",str(manifest),"--output",str(output),"--min-vessel-groups","2"])
    assert result.exit_code==0, result.output
    report=json.loads(output.read_text())
    nodes=report["nodes"][0]["children"]
    assert report["sample_count"]==3
    assert nodes[0]["display_name"]=="Cargo"
    assert nodes[0]["children"][0]["source_code"]=="C01S02"
    assert nodes[0]["children"][0]["display_name"]=="BulkCarrier"
    assert nodes[0]["children"][0]["distinct_vessel_count"]==2
    assert nodes[1]["children"][0]["training_eligible"] is False


def test_preprocess_representation_mask_and_crop():
    import numpy as np
    from sar_platform.preprocessing import PreprocessConfig, preprocess_array
    source=np.arange(36,dtype=np.float32).reshape(6,6)
    source[1,1]=7
    result,mask=preprocess_array(source,PreprocessConfig(crop_size=4,nodata=7))
    assert result.shape == (4,4) and mask.shape == (4,4)
    assert result.dtype == np.float32 and result.min() >= 0 and result.max() <= 1
    assert mask.sum() == 15
    assert not mask[0,0]  # the configured nodata value stays masked


def test_preprocess_requires_explicit_complex_representation():
    import numpy as np
    from sar_platform.preprocessing import PreprocessConfig, preprocess_array
    complex_image=np.ones((3,3),dtype=np.complex64)
    try:
        preprocess_array(complex_image,PreprocessConfig())
    except ValueError as error:
        assert "explicit amplitude or intensity" in str(error)
    else:
        raise AssertionError("native complex input should be rejected")


def test_source_display_preview_is_stretched_separately_from_model_input():
    from sar_platform.preprocessing import render_source_preview
    source=np.arange(64,dtype=np.float32).reshape(8,8)
    preview=render_source_preview(source,lower_percentile=0,upper_percentile=100)
    assert preview.shape==(8,8) and preview.dtype==np.uint8
    assert preview.min()==0 and preview.max()==255
    reduced=render_source_preview(np.ones((8,8),dtype=np.float32),max_side=4)
    assert reduced.shape==(4,4) and not reduced.any()
    nodata=render_source_preview(np.asarray([[0, 1, 2],[99, 3, 4],[5, 6, 7]],dtype=np.float32),lower_percentile=0,upper_percentile=100,nodata=99)
    assert nodata[1,0]==0 and nodata.max()==255


def test_training_emits_held_out_metrics_only_from_explicit_split(tmp_path: Path,monkeypatch):
    import json
    import pytest
    torch=pytest.importorskip("torch")
    pytest.importorskip("timm")
    from sar_platform.training import train_classifier
    import polars as pl
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI",f"sqlite:///{tmp_path/'mlflow.db'}")
    manifest=tmp_path/"samples.parquet"
    splits=tmp_path/"splits.parquet"
    processed=tmp_path/"processed"; processed.mkdir()
    rows=[]; split_rows=[]
    for label in (0,1):
        for part,amount in (("train",2),("validation",1),("calibration",1),("test",1)):
            for replicate in range(amount):
                sample_id=f"{label}{part}{replicate}".encode().hex().ljust(24,"0")[:24]
                rows.append({"sample_id":sample_id,"image_checksum":f"checksum-{sample_id}","vessel_group_id":f"vessel-{sample_id}","category_id":label,"subcategory_id":label})
                split_rows.append({"sample_id":sample_id,"split_id":part})
                rng=np.random.default_rng(label*100+replicate)
                array=rng.random((32,32),dtype=np.float32)
                np.save(processed/f"{sample_id}.npy",array,allow_pickle=False)
    pl.DataFrame(rows).write_parquet(manifest)
    pl.DataFrame(split_rows).write_parquet(splits)
    import hashlib
    (tmp_path/"splits.json").write_text(json.dumps({"schema_version":"2.0.0","protocol":"test-fixture-v1","seed":7,"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    report=train_classifier(manifest,splits,processed,tmp_path/"runs",architecture="sar_small_cnn",input_size=32,epochs=1,batch_size=2,min_class_support=1,patience=1,seed=7,device="cpu",loss_type="focal",label_smoothing=0.1,class_balanced_sampling=True,scheduler="cosine",gradient_accumulation_steps=2)
    run_dir=tmp_path/"runs"/report["run_id"]
    saved=json.loads((run_dir/"metrics.json").read_text())
    assert (run_dir/"model.pt").is_file()
    assert (run_dir/"test_predictions.npz").is_file()
    assert saved["task"]=="closed-set-flat-classification"
    assert saved["training_options"]=={"loss":"focal","focal_gamma":2.0,"label_smoothing":0.1,"class_balanced_sampling":True,"scheduler":"cosine","gradient_accumulation_steps":2,"mixed_precision":False,"augmentation":"none"}
    assert saved["tracking"]["provider"]=="MLflow"
    assert saved["partition_samples"]=={"train":4,"validation":2,"calibration":2,"test":2}
    assert "matthews_correlation_coefficient" in saved["metrics"]["test"]
    assert saved["metrics"]["test"]["top_2_accuracy"]==1.0
    assert saved["training_history"][0]["learning_rate"]==pytest.approx(0.0003)
    assert saved["training_history"][0]["next_learning_rate"]==pytest.approx(0.0)
    resumed=train_classifier(manifest,splits,processed,tmp_path/"runs",architecture="sar_small_cnn",input_size=32,epochs=1,batch_size=2,min_class_support=1,patience=1,seed=7,device="cpu",loss_type="focal",label_smoothing=0.1,class_balanced_sampling=True,scheduler="cosine",gradient_accumulation_steps=2,resume_from=run_dir/"latest-checkpoint.pt")
    assert resumed["resumed"] is True and resumed["run_id"]==report["run_id"]
    saved=json.loads((run_dir/"metrics.json").read_text())
    assert saved["resumed"] is True
    with pytest.raises(ValueError,match="configuration or dataset/split fingerprints"):
        train_classifier(manifest,splits,processed,tmp_path/"runs",architecture="sar_small_cnn",input_size=32,epochs=2,batch_size=2,min_class_support=1,patience=1,seed=7,device="cpu",loss_type="focal",label_smoothing=0.1,class_balanced_sampling=True,scheduler="cosine",gradient_accumulation_steps=2,resume_from=run_dir/"latest-checkpoint.pt")
    from sar_platform.export import export_flat_model
    contract=export_flat_model(run_dir)
    assert contract["contract_version"]=="1.0.0"
    assert contract["output"]["class_ids"]==[0,1]
    assert contract["parity"]["max_absolute_error"]<contract["parity"]["tolerance"]
    assert (run_dir/"model.onnx").is_file()
    calibrated=CliRunner().invoke(app,["calibrate",str(run_dir)])
    assert calibrated.exit_code==0,calibrated.output
    updated_contract=json.loads((run_dir/"model-contract.json").read_text())
    assert updated_contract["output"]["calibration_temperature"]==json.loads((run_dir/"metrics.json").read_text())["metrics"]["calibration"]["temperature"]
    evaluated=CliRunner().invoke(app,["evaluate",str(run_dir)])
    assert evaluated.exit_code==0,evaluated.output
    test_sample=np.load(run_dir/"test_predictions.npz",allow_pickle=False)["sample_ids"][0]
    from sar_platform.explain import explain_sample
    explanation=explain_sample(run_dir,str(test_sample),processed,tmp_path/"explanations",steps=4)
    explanation_bundle=np.load(tmp_path/"explanations"/f"{test_sample}-integrated_gradients.npz",allow_pickle=False)
    assert explanation["limitations"][0].startswith("Attribution is not")
    assert explanation_bundle["attribution"].shape==explanation_bundle["normalized_intensity"].shape
    grad_cam=explain_sample(run_dir,str(test_sample),processed,tmp_path/"explanations",method="grad_cam")
    grad_cam_bundle=np.load(tmp_path/"explanations"/f"{test_sample}-grad_cam.npz",allow_pickle=False)
    assert grad_cam["parameters"]["target_layer"].endswith("features.12")
    assert grad_cam_bundle["attribution"].shape==grad_cam_bundle["normalized_intensity"].shape
    assert np.isfinite(grad_cam_bundle["attribution"]).all()
    assert grad_cam_bundle["attribution"].min()>=0
    from sar_platform.research import extract_embeddings,evaluate_few_shot
    embedding_report=extract_embeddings(run_dir,manifest,splits,processed,tmp_path/"embeddings",batch_size=4,projections=("pca","umap","tsne"),tsne_max_samples=8)
    assert embedding_report["pca_status"]=="available"
    assert embedding_report["projections"]["pca"]["fit_scope"]=="train_only"
    assert embedding_report["projections"]["umap"]["fit_scope"]=="train_only"
    assert embedding_report["projections"]["tsne"]["fit_scope"]=="random_subset_of_all_displayed_samples"
    assert embedding_report["retrieval"]["same_group_excluded"] is True
    vector_path=tmp_path/"embeddings"/"embedding-vectors.f32"
    group_path=tmp_path/"embeddings"/"embedding-groups.json"
    assert vector_path.stat().st_size==embedding_report["sample_count"]*embedding_report["embedding_dimensions"]*4
    assert len(json.loads(group_path.read_text()))==embedding_report["sample_count"]
    with np.load(tmp_path/"embeddings"/"embeddings.npz",allow_pickle=False) as embedding_data:
        assert set(embedding_data["split_ids"].tolist())=={"train","validation","calibration","test"}
        assert embedding_data["pca_2d"].shape==(10,2)
        assert np.isfinite(embedding_data["umap_2d"]).all()
        assert np.isfinite(embedding_data["tsne_2d"]).all(axis=1).sum()==8
    episode_report=evaluate_few_shot(tmp_path/"embeddings"/"embeddings.npz",n_way=2,k_shot=1,episodes=4)
    assert episode_report["group_overlap_count"]==0
    from sar_platform.research import profile_model
    profile=profile_model(run_dir,processed,tmp_path/"profile.json",sample_count=2,batch_size=1,warmup=1,iterations=2,device="cpu")
    assert profile["evaluation_data"]=="held-out test partition, normalized intensity arrays"
    assert profile["parameter_count"]>0
    assert profile["latency_seconds"]["median"]>0
    assert profile["throughput_samples_per_second"]>0
    assert profile["peak_device_memory_bytes"] is None
    from sar_platform.model_card import generate_model_card
    model_card=generate_model_card(run_dir)
    assert "Checkpoint SHA-256" in model_card.read_text()
    assert "No held-out test metric" not in model_card.read_text()
    bundle_result=CliRunner().invoke(app,["publish-artifacts",str(run_dir),"--output",str(tmp_path/"release")])
    assert bundle_result.exit_code==0,bundle_result.output
    import zipfile
    with zipfile.ZipFile(tmp_path/"release"/f"{run_dir.name}-metadata.zip") as bundle:
        assert "ARTIFACTS.json" in bundle.namelist()
        assert "metrics.json" in bundle.namelist()
        assert "MODEL_CARD.md" in bundle.namelist()
        assert "model.pt" not in bundle.namelist()
    from sar_platform.research import analyze_long_tail
    long_tail=analyze_long_tail(run_dir)
    assert long_tail["support_basis"].startswith("distinct known vessel groups")
    assert long_tail["tiers"]["head"]["macro_f1"] is None
    assert len(long_tail["tiers"]["tail"]["classes"])==2


def test_missing_vessel_ids_do_not_inflate_training_group_support(tmp_path: Path):
    import hashlib
    import json
    import pytest
    pytest.importorskip("torch"); pytest.importorskip("timm")
    import polars as pl
    from sar_platform.training import train_classifier
    manifest=tmp_path/"samples.parquet"; split=tmp_path/"splits.parquet"; processed=tmp_path/"processed"; processed.mkdir()
    rows=[]; assignments=[]
    for label,part,groups in ((0,"train",["v0",None]),(1,"train",["v1","v2"]),(0,"validation",["v3"]),(1,"validation",["v4"]),(0,"calibration",["v5"]),(1,"calibration",["v6"]),(0,"test",["v7"]),(1,"test",["v8"])):
        for group in groups:
            sample_id=f"{len(rows):024x}"
            rows.append({"sample_id":sample_id,"image_checksum":f"hash-{sample_id}","vessel_group_id":group,"category_id":label})
            assignments.append({"sample_id":sample_id,"split_id":part})
    pl.DataFrame(rows).write_parquet(manifest); pl.DataFrame(assignments).write_parquet(split)
    (tmp_path/"splits.json").write_text(json.dumps({"protocol":"test-support-v1","seed":2,"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError,match="Fewer than two labels meet training sample and independent-vessel support"):
        train_classifier(manifest,split,processed,tmp_path/"runs",min_class_support=2,device="cpu")


def test_hierarchical_training_writes_parent_consistent_test_artifacts(tmp_path: Path,monkeypatch):
    import hashlib
    import json
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    import polars as pl
    from sar_platform.hierarchical_training import train_hierarchical
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI",f"sqlite:///{tmp_path/'hierarchical-mlflow.db'}")
    manifest=tmp_path/"samples.parquet"
    splits=tmp_path/"splits.parquet"
    processed=tmp_path/"processed"; processed.mkdir()
    rows=[]; split_rows=[]; counter=0
    for part in ("train","validation","calibration","test"):
        for category in (0,1):
            repeats=2 if part=="train" else 1
            for child in (0,1):
                for replicate in range(repeats):
                    sample_id=f"{counter:024x}"; counter+=1
                    rows.append({"sample_id":sample_id,"image_checksum":f"hash-{sample_id}","vessel_group_id":f"vessel-{part}-{category}-{child}-{replicate}","is_ship":True,"category_id":category,"subcategory_id":category*2+child})
                    split_rows.append({"sample_id":sample_id,"split_id":part})
                    np.save(processed/f"{sample_id}.npy",np.random.default_rng(counter).random((32,32),dtype=np.float32),allow_pickle=False)
        repeats=2 if part=="train" else 1
        for replicate in range(repeats):
            sample_id=f"{counter:024x}"; counter+=1
            rows.append({"sample_id":sample_id,"image_checksum":f"hash-{sample_id}","vessel_group_id":None,"is_ship":False,"category_id":None,"subcategory_id":None})
            split_rows.append({"sample_id":sample_id,"split_id":part})
            np.save(processed/f"{sample_id}.npy",np.random.default_rng(counter).random((32,32),dtype=np.float32),allow_pickle=False)
    pl.DataFrame(rows).write_parquet(manifest)
    pl.DataFrame(split_rows).write_parquet(splits)
    (tmp_path/"splits.json").write_text(json.dumps({"schema_version":"2.0.0","protocol":"hierarchical-test-v1","seed":3,"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    report=train_hierarchical(manifest,splits,processed,tmp_path/"runs",architecture="sar_small_cnn",input_size=32,epochs=1,batch_size=4,min_class_support=1,patience=1,seed=3,device="cpu",min_subcategory_confidence=0.9)
    run_dir=tmp_path/"runs"/report["run_id"]
    saved=json.loads((run_dir/"metrics.json").read_text())
    predictions=np.load(run_dir/"test_predictions.npz",allow_pickle=False)
    parent_indices=saved["subcategory_parent_indices"]
    for category,subcategory in zip(predictions["taxonomy_decoded_category"],predictions["taxonomy_decoded_subcategory"]):
        assert subcategory<0 or parent_indices[int(subcategory)]==int(category)
    assert saved["task"]=="hierarchical-object-category-subcategory-classification"
    assert saved["hierarchical_head"]=="parent-conditioned-v1"
    assert len(saved["parent_subcategory_temperatures"])==len(saved["class_ids"]["category"])
    assert saved["tracking"]["status"]=="FINISHED"
    assert saved["metrics"]["test"]["object"]["sample_count"]==5
    assert saved["metrics"]["test"]["subcategory"]["sample_count"]==4
    assert set(saved["metrics"]["test"]["subcategory"]["calibrated_by_parent"])=={"0","1"}
    assert saved["metrics"]["test"]["subcategory"]["prediction_basis"]=="child_head_conditioned_on_true_parent"
    assert all(item["fit"]["status"]=="fitted" for item in saved["metrics"]["calibration"]["subcategory"]["temperatures_by_parent"].values())
    assert saved["min_subcategory_confidence"]==0.9
    assert "taxonomy_subcategory_confidence" in predictions.files
    assert saved["metrics"]["test"]["taxonomy_constrained"]["minimum_subcategory_confidence"]==0.9
    resumed=train_hierarchical(manifest,splits,processed,tmp_path/"runs",architecture="sar_small_cnn",input_size=32,epochs=1,batch_size=4,min_class_support=1,patience=1,seed=3,device="cpu",min_subcategory_confidence=0.9,resume_from=run_dir/"latest-checkpoint.pt")
    assert resumed["resumed"] is True and resumed["run_id"]==report["run_id"]
    from sar_platform.export import export_hierarchical_model
    contract=export_hierarchical_model(run_dir)
    assert contract["task"]=="hierarchical-classification"
    assert contract["outputs"]["subcategory"]["parent_indices"]==parent_indices
    assert contract["outputs"]["subcategory"]["head_structure"]=="parent-conditioned-v1"
    assert len(contract["outputs"]["subcategory"]["parent_temperatures"])==len(saved["class_ids"]["category"])
    assert contract["outputs"]["subcategory"]["min_confidence"]==0.9
    assert contract["parity"]["max_absolute_error"]<=contract["parity"]["tolerance"]


def test_flat_training_evaluates_disjoint_unknown_category_protocol(tmp_path: Path,monkeypatch):
    import hashlib
    import json
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    import polars as pl
    from sar_platform.training import train_classifier
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI",f"sqlite:///{tmp_path/'open-mlflow.db'}")
    manifest=tmp_path/"samples.parquet"; splits=tmp_path/"splits.parquet"
    processed=tmp_path/"processed"; processed.mkdir()
    rows=[]; assignments=[]; counter=0
    partition_classes={"train":((0,2),(1,2)),"validation":((0,1),(1,1)),"calibration":((0,1),(1,1)),"test":((0,1),(1,1)),"unknown_validation":((2,2),),"unknown_test":((3,2),)}
    for partition,classes in partition_classes.items():
        for category,repeats in classes:
            for _ in range(repeats):
                sample_id=f"{counter:024x}"; counter+=1
                rows.append({"sample_id":sample_id,"image_checksum":f"hash-{sample_id}","vessel_group_id":f"vessel-{sample_id}","is_ship":True,"category_id":category,"subcategory_id":category})
                assignments.append({"sample_id":sample_id,"split_id":partition})
                np.save(processed/f"{sample_id}.npy",np.random.default_rng(counter).random((32,32),dtype=np.float32),allow_pickle=False)
    pl.DataFrame(rows).write_parquet(manifest); pl.DataFrame(assignments).write_parquet(splits)
    split_report={"schema_version":"1.0.0","protocol":"unknown-category-heldout-v1","seed":9,"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"unknown_validation_categories":[2],"unknown_test_categories":[3]}
    (tmp_path/"splits.json").write_text(json.dumps(split_report))
    report=train_classifier(manifest,splits,processed,tmp_path/"runs",label="category_id",architecture="resnet18",input_size=32,epochs=1,batch_size=4,min_class_support=1,patience=1,seed=9,device="cpu")
    run_dir=tmp_path/"runs"/report["run_id"]
    saved=json.loads((run_dir/"metrics.json").read_text())
    open_scores=np.load(run_dir/"open_set_predictions.npz",allow_pickle=False)
    validation_scores=json.loads((run_dir/"open_set_validation.json").read_text())
    assert saved["task"]=="flat-classification-with-open-set-evaluation"
    assert set(saved["metrics"]["open_set"]["methods"])=={"max_softmax","max_logit","entropy","energy","prototype_distance","mahalanobis","embedding_nearest_neighbor","openmax"}
    assert saved["metrics"]["open_set"]["methods"]["openmax"]["status"]=="unavailable"
    assert "at least 5" in saved["metrics"]["open_set"]["methods"]["openmax"]["reason"]
    assert saved["metrics"]["open_set"]["distance_reference_fit_partition"]=="train only"
    open_set_evaluation=CliRunner().invoke(app,["evaluate-openset",str(run_dir)])
    assert open_set_evaluation.exit_code==0,open_set_evaluation.output
    references=np.load(run_dir/"open_set_training_references.npz",allow_pickle=False)
    assert references["train_features"].shape[0]==4
    assert references["prototypes"].shape[0]==2
    assert len(open_scores["unknown_validation_sample_ids"])==2
    assert len(open_scores["unknown_test_sample_ids"])==2
    assert len(validation_scores["methods"]["max_softmax"]["known_scores"])==2
    assert len(validation_scores["methods"]["max_softmax"]["unknown_scores"])==2
    assert set(open_scores["unknown_validation_sample_ids"]).isdisjoint(open_scores["unknown_test_sample_ids"])
    from sar_platform.calibration import threshold_from_open_validation
    expected=threshold_from_open_validation(open_scores["max_softmax_known_validation"],open_scores["max_softmax_unknown_validation"])
    assert saved["metrics"]["open_set"]["methods"]["max_softmax"]["threshold_selection"]["threshold"]==expected["threshold"]
    from sar_platform.export import export_flat_model
    contract=export_flat_model(run_dir)
    assert contract["open_set"]["method"]=="max_softmax"
    assert contract["open_set"]["threshold"]==expected["threshold"]
    entropy_contract=export_flat_model(run_dir,open_set_method="entropy")
    assert entropy_contract["open_set"]["method"]=="entropy"
    assert entropy_contract["open_set"]["threshold"]==saved["metrics"]["open_set"]["methods"]["entropy"]["threshold_selection"]["threshold"]
    from sar_platform.research import extract_embeddings
    extract_embeddings(run_dir,manifest,splits,processed,tmp_path/"open-embeddings",batch_size=4)
    with np.load(tmp_path/"open-embeddings"/"embeddings.npz",allow_pickle=False) as atlas:
        unknown=~atlas["known_labels"]
        assert int(unknown.sum())==4
        assert set(atlas["split_ids"][unknown].tolist())=={"unknown_validation","unknown_test"}


def test_calibration_and_open_set_scores_use_explicit_score_direction():
    from sar_platform.calibration import calibration_metrics, fit_temperature, open_set_metrics, threshold_from_known_validation, unknown_scores
    logits=np.asarray([[4.,0.],[0.,4.],[2.,0.],[0.,2.]])
    targets=np.asarray([0,1,0,1])
    temperature,fit=fit_temperature(logits,targets)
    assert fit["status"]=="fitted" and temperature>0
    result=calibration_metrics(logits,targets,temperature=temperature,bins=5)
    assert 0<=result["expected_calibration_error"]<=1
    known=unknown_scores(logits,method="max_softmax",temperature=temperature)
    unknown=unknown_scores(np.asarray([[0.1,0.],[0.,0.1]]),method="max_softmax",temperature=temperature)
    threshold=threshold_from_known_validation(known,false_rejection_rate=0.25)
    metrics=open_set_metrics(known,unknown,threshold=threshold["threshold"])
    assert 0<=metrics["unknown_auroc"]<=1
    assert metrics["unknown_rejection_recall"]>=metrics["known_false_rejection_rate"]


def test_training_only_distance_scores_separate_far_queries():
    from sar_platform.calibration import distance_unknown_scores, fit_distance_references
    features=np.asarray([[0.,0.],[0.1,0.],[3.,3.],[3.1,3.]])
    targets=np.asarray([0,0,1,1])
    references=fit_distance_references(features,targets,n_classes=2)
    queries=np.asarray([[0.05,0.],[1.5,1.5]])
    for method in ("prototype_distance","mahalanobis","embedding_nearest_neighbor"):
        scores=distance_unknown_scores(queries,references,method=method)
        assert scores.shape==(2,)
        assert np.isfinite(scores).all()
        assert scores[1]>scores[0]


def test_hierarchical_loss_masks_missing_labels_and_decoder_enforces_parent():
    import pytest
    torch=pytest.importorskip("torch")
    from sar_platform.hierarchy import decode_hierarchy, hierarchical_loss
    object_logits=torch.tensor([[2.,-1.],[0.,1.]],requires_grad=True)
    category_logits=torch.tensor([[0.2,0.8],[0.9,0.1]],requires_grad=True)
    subcategory_logits=torch.tensor([[0.9,0.1,0.0],[0.1,0.8,0.1]],requires_grad=True)
    losses=hierarchical_loss(object_logits,category_logits,subcategory_logits,torch.tensor([0,-1]),torch.tensor([1,0]),torch.tensor([2,-1]),[0,0,1])
    losses["total"].backward()
    assert torch.isfinite(losses["total"]) and object_logits.grad is not None
    conditional_logits=torch.tensor([[2.,0.,100.]],requires_grad=True)
    conditional=hierarchical_loss(torch.zeros((1,2)),torch.zeros((1,2)),conditional_logits,torch.tensor([1]),torch.tensor([0]),torch.tensor([0]),[0,0,1],weights=(0.,0.,1.,0.))
    assert conditional["subcategory"].item()==pytest.approx(0.126928,abs=1e-5)
    conditional["total"].backward()
    assert conditional_logits.grad[0,2].item()==0.0
    with pytest.raises(ValueError,match="incompatible"):
        hierarchical_loss(torch.zeros((1,2)),torch.zeros((1,2)),torch.zeros((1,3)),torch.tensor([1]),torch.tensor([1]),torch.tensor([0]),[0,0,1])
    decoded=decode_hierarchy([[0.1,0.9],[0.8,0.2]],[[0.05,0.05,0.9],[0.05,0.05,0.9]],[0,0,1],min_subcategory_confidence=0.6)
    assert decoded==[{"category_index":1,"subcategory_index":2,"resolution":"subcategory","subcategory_confidence":1.0},{"category_index":0,"subcategory_index":None,"resolution":"category"}]


def test_parent_conditioned_subcategory_probabilities_are_joint_and_calibrated():
    import pytest
    pytest.importorskip("scipy")
    from sar_platform.hierarchy import parent_conditioned_probabilities
    joint=parent_conditioned_probabilities([[0.7,0.3]],[[2.,0.,4.,4.]],[0,0,1,1],[1.,2.])
    assert joint.sum(axis=1)==pytest.approx([1.0])
    assert joint[0,:2].sum()==pytest.approx(0.7)
    assert joint[0,2:].sum()==pytest.approx(0.3)


def test_few_shot_evaluation_requires_group_disjoint_support_and_query(tmp_path: Path):
    import pytest
    from sar_platform.research import evaluate_few_shot
    artifact=tmp_path/"embeddings.npz"
    np.savez_compressed(artifact,embeddings=np.asarray([[1,0],[0.9,0.1],[0,1],[0.1,0.9]],dtype=np.float32),labels=np.asarray([2,2,7,7]),split_ids=np.asarray(["train","test","train","test"]),vessel_group_ids=np.asarray(["v2-train","v2-test","v7-train","v7-test"]))
    report=evaluate_few_shot(artifact,n_way=2,k_shot=1,episodes=20,seed=3)
    assert report["protocol"]=="group-disjoint-train-support-test-query-v1"
    assert report["group_overlap_count"]==0
    assert report["episode_macro_accuracy_mean"]==1.0
    np.savez_compressed(artifact,embeddings=np.asarray([[1,0],[1,0]],dtype=np.float32),labels=np.asarray([2,2]),split_ids=np.asarray(["train","test"]),vessel_group_ids=np.asarray(["same-vessel","same-vessel"]))
    with pytest.raises(ValueError,match="overlap"):
        evaluate_few_shot(artifact,n_way=1,k_shot=1,episodes=2)


def test_condition_analysis_reports_real_support_and_unverified_spacing(tmp_path: Path):
    import json
    import polars as pl
    from sar_platform.research import analyze_conditions
    run_dir=tmp_path/"run"; run_dir.mkdir()
    np.savez_compressed(run_dir/"test_predictions.npz",sample_ids=np.asarray(["a","b","c","d"]),targets=np.asarray([0,0,1,1]),predictions=np.asarray([0,1,1,0]))
    manifest=tmp_path/"samples.parquet"
    pl.DataFrame({"sample_id":["a","b","c","d"],"vessel_group_id":["v1","v2","v3","v4"],"polarization_mode":["HH","HH","VV",None],"scene_center_look_angle_deg":[10.,20.,30.,40.],"vessel_length_m":[20.,30.,40.,50.],"vessel_width_m":[4.,5.,6.,7.],"range_pixel_spacing_m":[None,None,None,None],"azimuth_pixel_spacing_m":[None,None,None,None]}).write_parquet(manifest)
    import hashlib
    (run_dir/"metrics.json").write_text(json.dumps({"run_id":"fixture","task":"closed-set-flat-classification","class_ids":[3,8],"provenance":{"sample_manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}}))
    result=analyze_conditions(manifest,run_dir,tmp_path/"conditions.json",bins=2,bootstrap_replicates=100)
    assert result["conditions"]["polarization_mode"]["observed_test_samples"]==3
    assert result["conditions"]["scene_center_look_angle_deg"]["observed_test_samples"]==4
    assert result["unavailable"]["range_pixel_spacing_m"]["reason"].startswith("source spacing")
    assert json.loads((tmp_path/"conditions.json").read_text())["sample_count"]==4

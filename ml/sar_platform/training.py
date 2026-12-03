"""Dataset-backed single-channel classification training and evaluation."""
from __future__ import annotations

import hashlib
import json
import platform
import os
import secrets
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _device_for(torch: Any, requested: str) -> Any:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _classification_loss(
    logits: Any,
    targets: Any,
    *,
    loss_type: str,
    class_weights: Any,
    focal_gamma: float,
    label_smoothing: float,
) -> Any:
    import torch.nn.functional as F

    if loss_type not in {"cross_entropy", "weighted_cross_entropy", "focal"}:
        raise ValueError("loss_type must be cross_entropy, weighted_cross_entropy, or focal")
    if focal_gamma <= 0 or not 0 <= label_smoothing < 1:
        raise ValueError("focal_gamma must be positive and label_smoothing must be in [0, 1)")
    weights=class_weights if loss_type in {"weighted_cross_entropy","focal"} else None
    if loss_type=="focal":
        log_probabilities=F.log_softmax(logits,dim=1)
        probabilities=log_probabilities.exp()
        target_probabilities=probabilities.gather(1,targets[:,None]).squeeze(1)
        cross_entropy=F.cross_entropy(logits,targets,reduction="none",label_smoothing=label_smoothing)
        focal_weight=(1.0-target_probabilities).clamp_min(0.0).pow(focal_gamma)
        if weights is not None:
            focal_weight=focal_weight*weights[targets]
        return (focal_weight*cross_entropy).mean()
    return F.cross_entropy(logits,targets,weight=weights,label_smoothing=label_smoothing)


def _augment_sar_batch(values: Any, augmentation: str, torch: Any) -> Any:
    """Apply one explicitly selected experimental transform to training inputs."""
    if augmentation == "none":
        return values
    if augmentation == "intensity":
        gain = 0.8 + 0.4 * torch.rand((len(values), 1, 1, 1), device=values.device, dtype=values.dtype)
        offset = -0.05 + 0.1 * torch.rand((len(values), 1, 1, 1), device=values.device, dtype=values.dtype)
        return (values * gain + offset).clamp(0, 1)
    if augmentation == "speckle":
        # Unit-mean Gamma noise is a controlled ablation, not an acquisition-model claim.
        shape = torch.full_like(values, 25.0)
        return (values * torch.distributions.Gamma(shape, shape).sample()).clamp(0, 1)
    if augmentation == "rot90":
        rotations = torch.randint(0, 4, (len(values),), device=values.device)
        return torch.stack([torch.rot90(image, int(turns.item()), dims=(-2, -1)) for image, turns in zip(values, rotations)])
    if augmentation == "translate":
        import torch.nn.functional as F

        theta = torch.zeros((len(values), 2, 3), device=values.device, dtype=values.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, :, 2] = (torch.rand((len(values), 2), device=values.device, dtype=values.dtype) - 0.5) * 0.1
        grid = F.affine_grid(theta, values.shape, align_corners=False)
        return F.grid_sample(values, grid, mode="bilinear", padding_mode="reflection", align_corners=False).clamp(0, 1)
    if augmentation == "context_mask":
        masked = values.clone()
        height, width = values.shape[-2:]
        fill = values.flatten(2).median(dim=2).values[:, :, None, None]
        for index in range(len(values)):
            side = int(torch.randint(0, 4, (), device=values.device).item())
            fraction = 0.05 + 0.15 * float(torch.rand((), device=values.device).item())
            if side < 2:
                extent = max(1, int(height * fraction))
                rows = slice(0, extent) if side == 0 else slice(height - extent, height)
                masked[index, :, rows, :] = fill[index]
            else:
                extent = max(1, int(width * fraction))
                columns = slice(0, extent) if side == 2 else slice(width - extent, width)
                masked[index, :, :, columns] = fill[index]
        return masked
    raise ValueError("augmentation must be none, intensity, speckle, rot90, translate, or context_mask")


def train_classifier(
    manifest: Path,
    split_manifest: Path,
    processed_dir: Path,
    output_root: Path,
    *,
    label: str = "category_id",
    architecture: str = "resnet18",
    input_size: int = 224,
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 0.0003,
    min_class_support: int = 2,
    patience: int = 5,
    seed: int = 42,
    device: str = "auto",
    cpu_threads: int = 1,
    loss_type: str = "weighted_cross_entropy",
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
    class_balanced_sampling: bool = False,
    pretrained: bool = False,
    scheduler: str = "none",
    gradient_accumulation_steps: int = 1,
    mixed_precision: bool = False,
    resume_from: Path | None = None,
    augmentation: str = "none",
) -> dict[str, Any]:
    """Train a dataset-backed classifier and write provenance and metrics.

    An explicit unknown-category split adds validation-selected rejection
    thresholds and disjoint unknown-category test evaluation.
    """
    try:
        import torch
        import torch.nn.functional as F
        import timm
        from sklearn.metrics import (
            accuracy_score, balanced_accuracy_score, confusion_matrix,
            f1_score, matthews_corrcoef, precision_recall_fscore_support,
        )
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError("Training dependencies are missing. Install with `uv sync --group ml`.") from exc

    if label not in {"category_id", "subcategory_id"}:
        raise ValueError("label must be category_id or subcategory_id")
    if loss_type not in {"cross_entropy", "weighted_cross_entropy", "focal"}:
        raise ValueError("loss_type must be cross_entropy, weighted_cross_entropy, or focal")
    if focal_gamma<=0 or not 0<=label_smoothing<1:
        raise ValueError("focal_gamma must be positive and label_smoothing must be in [0, 1)")
    if scheduler not in {"none", "cosine", "plateau"}:
        raise ValueError("scheduler must be none, cosine, or plateau")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if augmentation not in {"none", "intensity", "speckle", "rot90", "translate", "context_mask"}:
        raise ValueError("augmentation must be none, intensity, speckle, rot90, translate, or context_mask")
    if min(input_size, epochs, batch_size, min_class_support, patience, cpu_threads) < 1:
        raise ValueError("input_size, epochs, batch_size, min_class_support and patience must be positive")
    for required in (manifest, split_manifest):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed arrays not found: {processed_dir}")

    split_report_path=split_manifest.with_suffix(".json")
    if not split_report_path.is_file():
        raise ValueError("Immutable split report is required beside the Parquet split manifest")
    split_report=json.loads(split_report_path.read_text(encoding="utf-8"))
    manifest_sha256=_sha256(manifest)
    if split_report.get("manifest_sha256")!=manifest_sha256:
        raise ValueError("Split report fingerprint does not match the sample manifest")
    open_set_protocol=split_report.get("protocol")=="unknown-category-heldout-v1"
    samples=pl.read_parquet(manifest)
    splits=pl.read_parquet(split_manifest)
    required_columns={"sample_id", "image_checksum", "vessel_group_id", label}
    if open_set_protocol:
        required_columns.add("is_ship")
    if missing:=required_columns-set(samples.columns):
        raise ValueError(f"Sample manifest missing columns: {sorted(missing)}")
    if not {"sample_id", "split_id"}.issubset(splits.columns):
        raise ValueError("Split manifest must contain sample_id and split_id")
    if samples["sample_id"].n_unique()!=samples.height or splits["sample_id"].n_unique()!=splits.height:
        raise ValueError("Sample and split manifests must have unique sample_id values")

    # The ingested canonical manifest includes a null split_id column. The
    # immutable split artifact is authoritative, so remove that placeholder
    # before joining to avoid Polars suffixing the real assignment column.
    if "split_id" in samples.columns:
        samples = samples.drop("split_id")
    joined=samples.join(splits.select("sample_id","split_id"),on="sample_id",how="inner")
    if joined.height!=splits.height:
        raise ValueError("Split manifest refers to samples absent from the dataset manifest")
    split_names=set(joined["split_id"].drop_nulls().unique().to_list())
    known_partitions={"train","validation","calibration","test"}
    expected_partitions=known_partitions|({"unknown_validation","unknown_test"} if open_set_protocol else set())
    if split_names!=expected_partitions:
        raise ValueError(f"Split partitions do not match the declared protocol: observed {sorted(split_names)}")
    if open_set_protocol and label!="category_id":
        raise ValueError("The unknown-category protocol must be trained with --label category_id")
    if split_report.get("protocol")=="unknown-category-heldout-v1":
        validation_unknown=set(split_report.get("unknown_validation_categories",[]))
        test_unknown=set(split_report.get("unknown_test_categories",[]))
        if not validation_unknown or not test_unknown or validation_unknown&test_unknown:
            raise ValueError("Open-set report must define non-empty, disjoint unknown validation and test categories")
        for partition,expected in (("unknown_validation",validation_unknown),("unknown_test",test_unknown)):
            observed={int(value) for value in joined.filter(pl.col("split_id")==partition).get_column("category_id").drop_nulls().unique().to_list()}
            if observed!=expected:
                raise ValueError(f"{partition} categories {sorted(observed)} do not match its declared held-out classes {sorted(expected)}")
        for partition in ("train","validation","calibration","test"):
            observed={int(value) for value in joined.filter(pl.col("split_id")==partition).get_column("category_id").drop_nulls().unique().to_list()}
            if observed&(validation_unknown|test_unknown):
                raise ValueError(f"Held-out unknown category appears in known {partition} partition")
    sample_level_baseline=split_report.get("protocol")=="random-stratified-v1"
    for key in ("vessel_group_id","image_checksum"):
        if key in joined.columns and not sample_level_baseline:
            leaked=(joined.filter(pl.col(key).is_not_null()).group_by(key).agg(pl.col("split_id").n_unique().alias("split_count")).filter(pl.col("split_count")>1))
            if leaked.height:
                raise ValueError(f"Split leakage detected across {key}: {leaked.height} group(s)")

    usable=joined.filter(pl.col(label).is_not_null())
    train_support=usable.filter(pl.col("split_id")=="train").group_by(label).agg(pl.len().alias("samples"),pl.col("vessel_group_id").drop_nulls().n_unique().alias("vessel_groups"))
    support_by_class={int(row[label]):{"samples":row["samples"],"vessel_groups":row["vessel_groups"]} for row in train_support.to_dicts()}
    eligible={class_id for class_id,support in support_by_class.items() if support["samples"]>=min_class_support and support["vessel_groups"]>=min_class_support}
    if len(eligible)<2:
        raise ValueError("Fewer than two labels meet training sample and independent-vessel support; no model was trained")
    class_ids=sorted(eligible)
    class_to_index={class_id:index for index,class_id in enumerate(class_ids)}
    selected=usable.filter(pl.col(label).is_in(class_ids)).to_dicts()
    partitions={name:[] for name in ("train","validation","calibration","test")}
    for row in selected:
        array_path=processed_dir/f"{row['sample_id']}.npy"
        if not array_path.is_file():
            raise FileNotFoundError(f"Missing processed input: {array_path}")
        partitions[row["split_id"]].append((row,array_path,class_to_index[int(row[label])]))
    if any(not partitions[name] for name in ("train","validation","test")):
        raise ValueError("Eligible classes left train, validation, or test without samples; calibration metrics will be unavailable if calibration support is absent")
    unknown_partitions={"unknown_validation":[],"unknown_test":[]}
    if open_set_protocol:
        for name in unknown_partitions:
            unknown_rows=joined.filter((pl.col("split_id")==name)&pl.col("is_ship").fill_null(False)&pl.col(label).is_not_null()).to_dicts()
            for row in unknown_rows:
                if int(row[label]) in class_to_index:
                    raise ValueError(f"Known training class {row[label]} appears in {name}")
                array_path=processed_dir/f"{row['sample_id']}.npy"
                if not array_path.is_file():
                    raise FileNotFoundError(f"Missing processed input: {array_path}")
                unknown_partitions[name].append((row,array_path,0))
            if not unknown_partitions[name]:
                raise ValueError(f"Open-set protocol has no ship samples in {name}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    chosen_device=_device_for(torch,device)
    if mixed_precision and chosen_device.type != "cuda":
        raise ValueError("mixed precision is currently supported only on CUDA; omit --mixed-precision for CPU or MPS")
    if chosen_device.type=="cpu":
        torch.set_num_threads(cpu_threads)

    class ArrayDataset(Dataset):
        def __init__(self, rows: list[tuple[dict[str,Any],Path,int]]): self.rows=rows
        def __len__(self): return len(self.rows)
        def __getitem__(self,index: int):
            row,path,class_index=self.rows[index]
            image=np.load(path,allow_pickle=False)
            if image.ndim!=2 or min(image.shape)<1:
                raise ValueError(f"Expected a 2D normalized intensity array for {row['sample_id']}; got {image.shape}")
            if not np.isfinite(image).all():
                raise ValueError(f"Non-finite model input for {row['sample_id']}")
            values=torch.from_numpy(np.asarray(image,dtype=np.float32)).unsqueeze(0).unsqueeze(0)
            if image.shape!=(input_size,input_size):
                values=F.interpolate(values,size=(input_size,input_size),mode="bilinear",align_corners=False)
            return values.squeeze(0),torch.tensor(class_index,dtype=torch.long),row["sample_id"]

    train_counts_by_index=np.bincount([entry[2] for entry in partitions["train"]],minlength=len(class_ids))
    train_sampler=None
    if class_balanced_sampling:
        from torch.utils.data import WeightedRandomSampler
        sample_weights=torch.as_tensor([1.0/train_counts_by_index[class_index] for _,_,class_index in partitions["train"]],dtype=torch.double)
        train_sampler=WeightedRandomSampler(sample_weights,num_samples=len(sample_weights),replacement=True)
    loaders={name:DataLoader(ArrayDataset(rows),batch_size=batch_size,shuffle=name=="train" and train_sampler is None,sampler=train_sampler if name=="train" else None,num_workers=0) for name,rows in partitions.items()}
    unknown_loaders={name:DataLoader(ArrayDataset(rows),batch_size=batch_size,shuffle=False,num_workers=0) for name,rows in unknown_partitions.items() if rows}
    from .models import create_flat_model
    model=create_flat_model(architecture,num_classes=len(class_ids),pretrained=pretrained).to(chosen_device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    lr_scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs) if scheduler=="cosine" else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=max(1,patience//2)) if scheduler=="plateau" else None)
    scaler=torch.amp.GradScaler("cuda",enabled=mixed_precision)
    weights=torch.tensor(len(partitions["train"])/(len(class_ids)*train_counts_by_index),dtype=torch.float32,device=chosen_device)
    def loss_for(logits: Any, targets: Any) -> Any:
        return _classification_loss(logits,targets,loss_type=loss_type,class_weights=weights,focal_gamma=focal_gamma,label_smoothing=label_smoothing)
    resume_signature={"architecture":architecture,"pretrained":pretrained,"label":label,"class_ids":class_ids,"input_size":input_size,"seed":seed,"batch_size":batch_size,"learning_rate":learning_rate,"epochs":epochs,"patience":patience,"loss_type":loss_type,"focal_gamma":focal_gamma,"label_smoothing":label_smoothing,"class_balanced_sampling":class_balanced_sampling,"scheduler":scheduler,"gradient_accumulation_steps":gradient_accumulation_steps,"mixed_precision":mixed_precision,"augmentation":augmentation,"sample_manifest_sha256":manifest_sha256,"split_manifest_sha256":_sha256(split_manifest)}
    if resume_from is None:
        run_id=f"{time.strftime('%Y%m%dT%H%M%S')}-{architecture}-{secrets.token_hex(3)}"
        run_dir=output_root/run_id
        run_dir.mkdir(parents=True,exist_ok=False)
        best_loss=float("inf"); epochs_without_improvement=0; history=[]; start_epoch=1; resumed=False
    else:
        resume_path=resume_from.resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        saved=torch.load(resume_path,map_location=chosen_device,weights_only=True)
        saved_signature=saved.get("resume_signature")
        if not isinstance(saved_signature,dict) or saved_signature!=resume_signature:
            raise ValueError("Resume checkpoint configuration or dataset/split fingerprints do not match this run")
        run_id=str(saved.get("run_id", "")); run_dir=resume_path.parent
        if not run_id or run_dir.name!=run_id or not (run_dir/"model.pt").is_file():
            raise ValueError("Resume checkpoint must belong to a run directory with its best model.pt")
        model.load_state_dict(saved["state_dict"],strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if lr_scheduler is not None:
            lr_scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict",{}))
        best_loss=float(saved["best_loss"]); epochs_without_improvement=int(saved["epochs_without_improvement"])
        history=list(saved["history"]); start_epoch=int(saved["epoch"])+1; resumed=True

    def evaluate(loader: Any, collect: bool=False):
        model.eval(); total_loss=0.0; total=0; truth=[]; predicted=[]; sample_ids=[]; logit_values=[]
        with torch.no_grad():
            for inputs,targets,ids in loader:
                inputs=inputs.to(chosen_device); targets=targets.to(chosen_device)
                logits=model(inputs); loss=loss_for(logits,targets)
                total_loss+=float(loss.item())*len(targets); total+=len(targets)
                truth.extend(targets.cpu().tolist()); predicted.extend(logits.argmax(1).cpu().tolist()); sample_ids.extend(ids)
                if collect: logit_values.extend(logits.cpu().tolist())
        metrics={"loss":total_loss/max(total,1),"accuracy":accuracy_score(truth,predicted),"macro_f1":f1_score(truth,predicted,average="macro",zero_division=0)}
        return (metrics,truth,predicted,sample_ids,np.asarray(logit_values,dtype=np.float64)) if collect else metrics

    for epoch in range(start_epoch,epochs+1):
        epoch_learning_rate=float(optimizer.param_groups[0]["lr"])
        model.train(); running_loss=0.0; seen=0
        batch_count=len(loaders["train"]); pending=0
        optimizer.zero_grad(set_to_none=True)
        for batch_index,(inputs,targets,_) in enumerate(loaders["train"]):
            inputs=inputs.to(chosen_device); targets=targets.to(chosen_device)
            inputs=_augment_sar_batch(inputs,augmentation,torch)
            with torch.autocast(device_type=chosen_device.type,dtype=torch.float16,enabled=mixed_precision):
                loss=loss_for(model(inputs),targets)
            scaler.scale(loss/gradient_accumulation_steps).backward(); pending+=1
            if pending==gradient_accumulation_steps or batch_index+1==batch_count:
                if pending<gradient_accumulation_steps:
                    scaler.unscale_(optimizer)
                    correction=gradient_accumulation_steps/pending
                    for parameter in model.parameters():
                        if parameter.grad is not None: parameter.grad.mul_(correction)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); pending=0
            running_loss+=float(loss.item())*len(targets); seen+=len(targets)
        validation=evaluate(loaders["validation"])
        if lr_scheduler is not None:
            lr_scheduler.step(validation["loss"]) if scheduler=="plateau" else lr_scheduler.step()
        epoch_record={"epoch":epoch,"train_loss":running_loss/max(seen,1),"validation_loss":validation["loss"],"validation_accuracy":validation["accuracy"],"validation_macro_f1":validation["macro_f1"]}
        epoch_record["learning_rate"]=epoch_learning_rate
        epoch_record["next_learning_rate"]=float(optimizer.param_groups[0]["lr"])
        history.append(epoch_record)
        if validation["loss"]<best_loss:
            best_loss=validation["loss"]; epochs_without_improvement=0
            temporary=run_dir/"checkpoint.tmp"
            torch.save({"state_dict":model.state_dict(),"architecture":architecture,"class_ids":class_ids,"input_size":input_size,"seed":seed},temporary)
            temporary.replace(run_dir/"model.pt")
        else:
            epochs_without_improvement+=1
        latest={"state_dict":model.state_dict(),"architecture":architecture,"class_ids":class_ids,"input_size":input_size,"seed":seed,"run_id":run_id,"resume_signature":resume_signature,"optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":lr_scheduler.state_dict() if lr_scheduler is not None else None,"scaler_state_dict":scaler.state_dict(),"epoch":epoch,"best_loss":best_loss,"epochs_without_improvement":epochs_without_improvement,"history":history}
        temporary=run_dir/"latest-checkpoint.tmp"; torch.save(latest,temporary); temporary.replace(run_dir/"latest-checkpoint.pt")
        if epochs_without_improvement>=patience: break

    checkpoint=torch.load(run_dir/"model.pt",map_location=chosen_device,weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    from .calibration import calibration_metrics, fit_temperature
    from scipy.special import softmax
    if partitions["calibration"]:
        calibration_metrics_raw,calibration_truth,_,calibration_sample_ids,calibration_logits=evaluate(loaders["calibration"],collect=True)
    else:
        calibration_metrics_raw={"loss":None}; calibration_truth=[]; calibration_sample_ids=[]; calibration_logits=np.empty((0,len(class_ids)))
    if np.unique(calibration_truth).size>=2:
        temperature,temperature_fit=fit_temperature(calibration_logits,np.asarray(calibration_truth))
    else:
        temperature=1.0
        temperature_fit={"status":"unavailable","reason":"calibration partition has fewer than two eligible classes","samples":len(calibration_truth)}
    np.savez_compressed(run_dir/"calibration_predictions.npz",sample_ids=np.asarray(calibration_sample_ids),targets=np.asarray(calibration_truth),logits=calibration_logits,class_ids=np.asarray(class_ids))
    test_metrics,truth,predicted,sample_ids,test_logits=evaluate(loaders["test"],collect=True)
    precision,recall,f1,support=precision_recall_fscore_support(truth,predicted,labels=list(range(len(class_ids))),zero_division=0)
    confusion=confusion_matrix(truth,predicted,labels=list(range(len(class_ids))))
    top_k=min(2,len(class_ids))
    top_k_predictions=np.argsort(test_logits,axis=1)[:,-top_k:]
    top_k_accuracy=float(np.mean(np.any(top_k_predictions==np.asarray(truth)[:,None],axis=1)))
    test_metrics.update({"balanced_accuracy":balanced_accuracy_score(truth,predicted),"weighted_f1":f1_score(truth,predicted,average="weighted",zero_division=0),"macro_precision":float(np.mean(precision)),"macro_recall":float(np.mean(recall)),"matthews_correlation_coefficient":float(matthews_corrcoef(truth,predicted)),"top_2_accuracy":top_k_accuracy})
    calibrated_test=calibration_metrics(test_logits,np.asarray(truth),temperature=temperature)
    calibrated_calibration=calibration_metrics(calibration_logits,np.asarray(calibration_truth),temperature=temperature) if calibration_truth else None
    np.savez_compressed(run_dir/"test_predictions.npz",sample_ids=np.asarray(sample_ids),targets=np.asarray(truth),predictions=np.asarray(predicted),logits=test_logits,temperature_scaled_probabilities=softmax(test_logits/temperature,axis=1),class_ids=np.asarray(class_ids),confusion_matrix=confusion)
    open_set_report=None
    if open_set_protocol:
        from .calibration import distance_unknown_scores, fit_distance_references, fit_openmax_reference, open_set_metrics, openmax_probabilities, threshold_from_open_validation, unknown_scores
        def collect_outputs(loader: Any, *, with_targets: bool=False) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
            model.eval(); logits=[]; embeddings=[]; ids=[]; labels=[]
            with torch.no_grad():
                for inputs,targets,sample_ids_ in loader:
                    inputs=inputs.to(chosen_device)
                    logits.extend(model(inputs).cpu().tolist())
                    features=model.forward_head(model.forward_features(inputs),pre_logits=True)
                    if features.ndim>2: features=features.flatten(1)
                    embeddings.extend(features.cpu().tolist()); ids.extend(sample_ids_)
                    if with_targets: labels.extend(targets.tolist())
            return np.asarray(logits,dtype=np.float64),np.asarray(embeddings,dtype=np.float64),np.asarray(ids),np.asarray(labels,dtype=np.int64)
        train_logits,train_features,_,train_targets=collect_outputs(loaders["train"],with_targets=True)
        validation_logits,validation_features,_,_=collect_outputs(loaders["validation"])
        unknown_validation_logits,unknown_validation_features,unknown_validation_ids,_=collect_outputs(unknown_loaders["unknown_validation"])
        unknown_test_logits,unknown_test_features,unknown_test_ids,_=collect_outputs(unknown_loaders["unknown_test"])
        _,test_features,_,_=collect_outputs(loaders["test"])
        distance_references=fit_distance_references(train_features,train_targets,n_classes=len(class_ids))
        score_methods=("max_softmax","max_logit","entropy","energy","prototype_distance","mahalanobis","embedding_nearest_neighbor")
        open_set_methods={}; validation_score_arrays={}; test_score_arrays={}; validation_lab_data={}
        for method in score_methods:
            if method in {"prototype_distance","mahalanobis","embedding_nearest_neighbor"}:
                known_validation_scores=distance_unknown_scores(validation_features,distance_references,method=method)
                unknown_validation_scores=distance_unknown_scores(unknown_validation_features,distance_references,method=method)
                known_test_scores=distance_unknown_scores(test_features,distance_references,method=method)
                unknown_test_scores=distance_unknown_scores(unknown_test_features,distance_references,method=method)
            else:
                known_validation_scores=unknown_scores(validation_logits,method=method,temperature=temperature)
                unknown_validation_scores=unknown_scores(unknown_validation_logits,method=method,temperature=temperature)
                known_test_scores=unknown_scores(test_logits,method=method,temperature=temperature)
                unknown_test_scores=unknown_scores(unknown_test_logits,method=method,temperature=temperature)
            threshold=threshold_from_open_validation(known_validation_scores,unknown_validation_scores)
            open_set_methods[method]={"threshold_selection":threshold,"test":open_set_metrics(known_test_scores,unknown_test_scores,threshold=threshold["threshold"],known_correct=np.asarray(truth)==np.asarray(predicted))}
            validation_lab_data[method]={"known_scores":known_validation_scores.tolist(),"unknown_scores":unknown_validation_scores.tolist(),"selected_threshold":threshold["threshold"]}
            validation_score_arrays[f"{method}_unknown_validation"]=unknown_validation_scores
            validation_score_arrays[f"{method}_known_validation"]=known_validation_scores
            test_score_arrays[f"{method}_unknown_test"]=unknown_test_scores
            test_score_arrays[f"{method}_known_test"]=known_test_scores
        openmax_references=None
        try:
            openmax_references=fit_openmax_reference(train_logits,train_targets,tail_size=20,alpha=10,minimum_correct_support=5)
            known_validation_scores=openmax_probabilities(validation_logits,openmax_references)[:,-1]
            unknown_validation_scores=openmax_probabilities(unknown_validation_logits,openmax_references)[:,-1]
            known_test_scores=openmax_probabilities(test_logits,openmax_references)[:,-1]
            unknown_test_scores=openmax_probabilities(unknown_test_logits,openmax_references)[:,-1]
            threshold=threshold_from_open_validation(known_validation_scores,unknown_validation_scores)
            open_set_methods["openmax"]={"status":"evaluated","threshold_selection":threshold,"test":open_set_metrics(known_test_scores,unknown_test_scores,threshold=threshold["threshold"],known_correct=np.asarray(truth)==np.asarray(predicted))}
            validation_lab_data["openmax"]={"known_scores":known_validation_scores.tolist(),"unknown_scores":unknown_validation_scores.tolist(),"selected_threshold":threshold["threshold"]}
            validation_score_arrays["openmax_unknown_validation"]=unknown_validation_scores
            validation_score_arrays["openmax_known_validation"]=known_validation_scores
            test_score_arrays["openmax_unknown_test"]=unknown_test_scores
            test_score_arrays["openmax_known_test"]=known_test_scores
        except ValueError as exc:
            open_set_methods["openmax"]={"status":"unavailable","reason":str(exc)}
        np.savez_compressed(run_dir/"open_set_predictions.npz",unknown_validation_sample_ids=unknown_validation_ids,unknown_test_sample_ids=unknown_test_ids,**validation_score_arrays,**test_score_arrays)
        reference_arrays={"prototypes":distance_references["prototypes"],"precision":distance_references["precision"],"train_features":distance_references["train_features"],"train_targets":train_targets,"class_ids":np.asarray(class_ids,dtype=np.int64)}
        if openmax_references is not None:
            reference_arrays.update({f"openmax_{key}":value for key,value in openmax_references.items() if isinstance(value,np.ndarray)})
            reference_arrays["openmax_alpha"]=np.asarray(openmax_references["alpha"],dtype=np.int64)
        np.savez_compressed(run_dir/"open_set_training_references.npz",**reference_arrays)
        (run_dir/"open_set_validation.json").write_text(json.dumps({"schema_version":"1.0.0","score_direction":"larger scores indicate more unknown","methods":validation_lab_data},indent=2),encoding="utf-8")
        open_set_report={"protocol":"unknown-category-heldout-v1","unknown_validation_categories":split_report["unknown_validation_categories"],"unknown_test_categories":split_report["unknown_test_categories"],"known_validation_samples":len(validation_logits),"unknown_validation_samples":len(unknown_validation_logits),"known_test_samples":len(test_logits),"unknown_test_samples":len(unknown_test_logits),"score_direction":"larger scores indicate more unknown","validation_score_artifact":"open_set_validation.json","distance_reference_artifact":"open_set_training_references.npz","distance_reference_fit_partition":"train only","methods":open_set_methods}
    limitations=["Temperature scaling is fit on the dedicated calibration partition after early stopping on validation.","Preprocessing uses per-image percentile normalization; this run does not fit training-only normalization statistics.","Class eligibility uses training sample and known-vessel group support only; unsupported labels are left unscored.","This result describes only the supplied FUSAR-Ship release and split, not cross-satellite generalization."]
    if not open_set_protocol:
        limitations.insert(0,"Closed-set metrics only; use the explicit unknown-category-heldout-v1 protocol for open-set evaluation.")
    if sample_level_baseline:
        limitations.append("This random-stratified sample-level comparison permits vessel and exact-duplicate leakage across partitions; use a connected-group protocol for primary evaluation.")
    partition_samples={part:len(entries) for part,entries in partitions.items()}
    if open_set_protocol:
        partition_samples.update({part:len(entries) for part,entries in unknown_partitions.items()})
    report={"artifact_schema":"sar-vessel-experiment-v1","run_id":run_id,"dataset_version":"FUSAR-Ship-1.0","split_protocol":split_report.get("protocol"),"split_seed":split_report.get("seed"),"task":"flat-classification-with-open-set-evaluation" if open_set_protocol else "closed-set-flat-classification","label_field":label,"architecture":architecture,"pretrained":pretrained,"resumed":resumed,"training_options":{"loss":loss_type,"focal_gamma":focal_gamma if loss_type=="focal" else None,"label_smoothing":label_smoothing,"class_balanced_sampling":class_balanced_sampling,"scheduler":scheduler,"gradient_accumulation_steps":gradient_accumulation_steps,"mixed_precision":mixed_precision,"augmentation":augmentation},"parameter_count":sum(parameter.numel() for parameter in model.parameters()),"checkpoint_bytes":(run_dir/"model.pt").stat().st_size,"software":{"python":platform.python_version(),"torch":torch.__version__,"timm":timm.__version__},"device":str(chosen_device),"cpu_threads":cpu_threads if chosen_device.type=="cpu" else None,"seed":seed,"input_size":input_size,"optimizer":"AdamW","learning_rate":learning_rate,"batch_size":batch_size,"max_epochs":epochs,"epochs_completed":len(history),"early_stopping_patience":patience,"class_ids":class_ids,"class_to_index":{str(k):v for k,v in class_to_index.items()},"training_support_by_class":{str(class_id):support_by_class[class_id] for class_id in class_ids},"excluded_train_labels_below_sample_or_vessel_group_support":sorted(set(support_by_class)-set(class_ids)),"unscored_samples_by_partition":{part:sum(row.get(label) is not None and int(row[label]) not in class_to_index for row in joined.filter(pl.col("split_id")==part).to_dicts()) for part in sorted(known_partitions)},"partition_samples":partition_samples,"metrics":{"validation_best_loss":best_loss,"calibration":{"fit":temperature_fit,"temperature":temperature,"partition_loss":calibration_metrics_raw["loss"],"calibrated":calibrated_calibration},"test":test_metrics,"test_calibrated":calibrated_test,"per_class":[{"class_id":class_ids[i],"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])} for i in range(len(class_ids))],"open_set":open_set_report},"training_history":history,"provenance":{"sample_manifest_sha256":manifest_sha256,"split_manifest_sha256":_sha256(split_manifest),"split_report_sha256":_sha256(split_report_path),"preprocessing_configuration":json.loads((processed_dir/"preprocess-report.json").read_text()).get("configuration") if (processed_dir/"preprocess-report.json").exists() else None},"limitations":limitations}
    import mlflow
    tracking_uri=os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///./mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("SAR Vessel Recognition")
    with mlflow.start_run(run_name=run_id) as mlflow_run:
        mlflow.log_params({"architecture":architecture,"pretrained":pretrained,"loss":loss_type,"focal_gamma":focal_gamma if loss_type=="focal" else None,"label_smoothing":label_smoothing,"class_balanced_sampling":class_balanced_sampling,"scheduler":scheduler,"gradient_accumulation_steps":gradient_accumulation_steps,"mixed_precision":mixed_precision,"augmentation":augmentation,"label_field":label,"seed":seed,"input_size":input_size,"batch_size":batch_size,"learning_rate":learning_rate,"min_class_support":min_class_support,"sample_manifest_sha256":report["provenance"]["sample_manifest_sha256"],"split_manifest_sha256":report["provenance"]["split_manifest_sha256"]})
        mlflow.log_metrics({f"test.{key}":float(value) for key,value in test_metrics.items() if isinstance(value,(int,float))})
        mlflow.log_metrics({f"test_calibrated.{key}":float(value) for key,value in calibrated_test.items() if isinstance(value,(int,float))})
        mlflow.log_metric("calibration.temperature",float(temperature))
        if open_set_report:
            for method, values in open_set_report["methods"].items():
                if values.get("status")=="unavailable":
                    continue
                mlflow.log_metric(f"open_set.{method}.threshold",values["threshold_selection"]["threshold"])
                for metric,value in values["test"].items():
                    if isinstance(value,(int,float)):
                        mlflow.log_metric(f"open_set.{method}.{metric}",float(value))
        mlflow.set_tags({"task":report["task"],"pretrained":str(pretrained).lower(),"dataset_version":"FUSAR-Ship-1.0","open_set_protocol":"unknown-category-heldout-v1" if open_set_protocol else "none"})
        report["tracking"]={"provider":"MLflow","experiment_name":"SAR Vessel Recognition","run_id":mlflow_run.info.run_id,"status":"FINISHED"}
        (run_dir/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        mlflow.log_artifact(str(run_dir/"metrics.json"),artifact_path="reports")
        mlflow.log_artifact(str(run_dir/"model.pt"),artifact_path="models")
        mlflow.log_artifact(str(run_dir/"test_predictions.npz"),artifact_path="predictions")
        if open_set_report:
            mlflow.log_artifact(str(run_dir/"open_set_predictions.npz"),artifact_path="predictions")
            mlflow.log_artifact(str(run_dir/"open_set_training_references.npz"),artifact_path="references")
            mlflow.log_artifact(str(run_dir/"open_set_validation.json"),artifact_path="validation")
    return report

"""Calibration and score utilities for real, partitioned model outputs."""
from __future__ import annotations

from typing import Any
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import weibull_min
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Fit scalar temperature on a dedicated known-class calibration partition."""
    logits=np.asarray(logits,dtype=np.float64)
    targets=np.asarray(targets,dtype=np.int64)
    if logits.ndim!=2 or targets.ndim!=1 or logits.shape[0]!=targets.shape[0] or not logits.shape[0]:
        raise ValueError("Expected non-empty [samples, classes] logits and [samples] targets")
    if not np.isfinite(logits).all() or targets.min()<0 or targets.max()>=logits.shape[1]:
        raise ValueError("Logits or target indices are invalid")
    if np.unique(targets).size<2:
        return 1.0,{"status":"unavailable","reason":"calibration partition has fewer than two eligible classes","samples":int(targets.size)}
    import torch
    tensor_logits=torch.tensor(logits,dtype=torch.float64)
    tensor_targets=torch.tensor(targets,dtype=torch.long)
    log_temperature=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([log_temperature],lr=0.1,max_iter=50,line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        temperature=log_temperature.exp().clamp(0.05,100.0)
        loss=torch.nn.functional.cross_entropy(tensor_logits/temperature,tensor_targets)
        loss.backward()
        return loss
    before=float(torch.nn.functional.cross_entropy(tensor_logits,tensor_targets).item())
    optimizer.step(closure)
    temperature=float(log_temperature.detach().exp().clamp(0.05,100.0).item())
    after=float(torch.nn.functional.cross_entropy(tensor_logits/temperature,tensor_targets).item())
    return temperature,{"status":"fitted","samples":int(targets.size),"classes":int(np.unique(targets).size),"nll_before":before,"nll_after":after}


def calibration_metrics(logits: np.ndarray, targets: np.ndarray, *, temperature: float=1.0, bins: int=15) -> dict[str, Any]:
    logits=np.asarray(logits,dtype=np.float64)
    targets=np.asarray(targets,dtype=np.int64)
    if logits.ndim!=2 or targets.ndim!=1 or logits.shape[0]!=targets.shape[0] or not targets.size:
        raise ValueError("Expected non-empty [samples, classes] logits and [samples] targets")
    if temperature<=0 or bins<1 or targets.min()<0 or targets.max()>=logits.shape[1]:
        raise ValueError("Invalid temperature, bin count, or target index")
    scaled=logits/temperature
    probabilities=softmax(scaled,axis=1)
    prediction=probabilities.argmax(axis=1)
    confidence=probabilities.max(axis=1)
    correct=(prediction==targets).astype(np.float64)
    one_hot=np.eye(logits.shape[1],dtype=np.float64)[targets]
    edges=np.linspace(0,1,bins+1)
    reliability=[]; ece=0.0
    for index in range(bins):
        selected=(confidence>=edges[index]) & ((confidence<edges[index+1]) if index<bins-1 else (confidence<=edges[index+1]))
        count=int(selected.sum())
        if count:
            mean_confidence=float(confidence[selected].mean()); accuracy=float(correct[selected].mean())
            ece+=(count/targets.size)*abs(mean_confidence-accuracy)
        else:
            mean_confidence=None; accuracy=None
        reliability.append({"lower":float(edges[index]),"upper":float(edges[index+1]),"count":count,"mean_confidence":mean_confidence,"accuracy":accuracy})
    nll=float(np.mean(logsumexp(scaled,axis=1)-scaled[np.arange(targets.size),targets]))
    brier=float(np.mean(np.sum((probabilities-one_hot)**2,axis=1)))
    return {"temperature":float(temperature),"expected_calibration_error":float(ece),"negative_log_likelihood":nll,"brier_score":brier,"reliability_bins":reliability}


def unknown_scores(logits: np.ndarray, *, method: str="max_softmax", temperature: float=1.0) -> np.ndarray:
    """Return scores where larger values consistently indicate more unknown."""
    logits=np.asarray(logits,dtype=np.float64)
    if logits.ndim!=2 or not np.isfinite(logits).all() or temperature<=0:
        raise ValueError("Expected finite [samples, classes] logits and positive temperature")
    if method=="max_softmax":
        return 1.0-softmax(logits/temperature,axis=1).max(axis=1)
    if method=="max_logit":
        return -logits.max(axis=1)
    if method=="entropy":
        probabilities=softmax(logits/temperature,axis=1)
        return -np.sum(probabilities*np.log(np.clip(probabilities,1e-15,1)),axis=1)
    if method=="energy":
        return -temperature*logsumexp(logits/temperature,axis=1)
    raise ValueError(f"Unsupported open-set score method: {method}")


def fit_distance_references(features: np.ndarray, targets: np.ndarray, *, n_classes: int) -> dict[str, np.ndarray]:
    """Fit prototype and shared-covariance references on training features only."""
    features=np.asarray(features,dtype=np.float64)
    targets=np.asarray(targets,dtype=np.int64)
    if features.ndim!=2 or targets.ndim!=1 or features.shape[0]!=targets.size or not features.size or not np.isfinite(features).all():
        raise ValueError("Expected finite training features [samples, dimensions] and aligned targets")
    if n_classes<2 or targets.min()<0 or targets.max()>=n_classes:
        raise ValueError("Invalid class count or training target")
    counts=np.bincount(targets,minlength=n_classes)
    if np.any(counts==0):
        raise ValueError("Every eligible class needs training features for distance scoring")
    means=np.stack([features[targets==index].mean(axis=0) for index in range(n_classes)])
    centered=features-means[targets]
    covariance=(centered.T@centered)/max(features.shape[0]-n_classes,1)
    # A small scale-relative ridge keeps inversion stable in high-dimensional embeddings.
    ridge=max(float(np.trace(covariance))/features.shape[1],1e-12)*1e-4
    precision=np.linalg.pinv(covariance+np.eye(features.shape[1])*ridge,hermitian=True)
    return {"prototypes":means,"precision":precision,"train_features":features}


def distance_unknown_scores(features: np.ndarray, references: dict[str,np.ndarray], *, method: str, chunk_size: int=256) -> np.ndarray:
    """Score high distance as unknown using training-only prototype/reference data."""
    features=np.asarray(features,dtype=np.float64)
    if features.ndim!=2 or not np.isfinite(features).all() or chunk_size<1:
        raise ValueError("Expected finite query features and positive chunk size")
    prototypes=references["prototypes"]
    if method=="prototype_distance":
        output=[]
        for start in range(0,len(features),chunk_size):
            deltas=features[start:start+chunk_size,None,:]-prototypes[None,:,:]
            output.extend(np.sqrt(np.maximum((deltas**2).sum(axis=2).min(axis=1),0.0)).tolist())
        return np.asarray(output,dtype=np.float64)
    if method=="mahalanobis":
        precision=references["precision"]
        output=[]
        for start in range(0,len(features),chunk_size):
            deltas=features[start:start+chunk_size,None,:]-prototypes[None,:,:]
            distances=np.einsum("ncd,de,nce->nc",deltas,precision,deltas,optimize=True)
            output.extend(np.sqrt(np.maximum(distances.min(axis=1),0.0)).tolist())
        return np.asarray(output,dtype=np.float64)
    if method=="embedding_nearest_neighbor":
        train=references["train_features"]
        output=[]
        for start in range(0,len(features),chunk_size):
            block=features[start:start+chunk_size]
            squared=(block**2).sum(axis=1,keepdims=True)+(train**2).sum(axis=1)[None,:]-2.0*block@train.T
            output.extend(np.sqrt(np.maximum(squared.min(axis=1),0.0)).tolist())
        return np.asarray(output,dtype=np.float64)
    raise ValueError(f"Unsupported representation distance method: {method}")


def fit_openmax_reference(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    tail_size: int = 20,
    alpha: int = 10,
    minimum_correct_support: int = 5,
) -> dict[str, np.ndarray | int]:
    """Fit OpenMax class activation means and Weibull tails on training logits.

    This implementation follows the activation-vector and EVT-tail approach:
    class means and distance tails use correctly classified training examples
    only. It is experimental and intentionally unavailable if any class lacks
    enough support for a stable tail fit.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if (
        logits.ndim != 2
        or targets.ndim != 1
        or logits.shape[0] != targets.size
        or not logits.size
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite training logits [samples, classes] and aligned targets")
    if tail_size < 3 or minimum_correct_support < 3 or alpha < 1:
        raise ValueError("OpenMax tail size, minimum support, and alpha must be positive and supportable")
    class_count = logits.shape[1]
    if targets.min() < 0 or targets.max() >= class_count:
        raise ValueError("OpenMax training targets are outside the logit class range")
    positive_activations = np.maximum(logits, 0.0)
    correct = positive_activations.argmax(axis=1) == targets
    means = []
    shapes = []
    scales = []
    supports = []
    effective_tails = []
    for class_index in range(class_count):
        class_activations = positive_activations[correct & (targets == class_index)]
        if len(class_activations) < minimum_correct_support:
            raise ValueError(
                f"class index {class_index} has {len(class_activations)} correctly classified training samples; "
                f"OpenMax requires at least {minimum_correct_support}"
            )
        mean_activation = class_activations.mean(axis=0)
        distances = np.linalg.norm(class_activations - mean_activation, axis=1)
        tail_count = min(tail_size, len(distances))
        tail = np.sort(distances)[-tail_count:]
        if not np.isfinite(tail).all() or float(tail.max()) <= np.finfo(np.float64).eps:
            raise ValueError(f"class index {class_index} has no non-zero activation-distance tail")
        try:
            shape, _location, scale = weibull_min.fit(tail, floc=0.0)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            raise ValueError(f"class index {class_index} Weibull tail fit failed: {exc}") from exc
        if not np.isfinite(shape) or not np.isfinite(scale) or shape <= 0 or scale <= 0:
            raise ValueError(f"class index {class_index} produced invalid Weibull parameters")
        means.append(mean_activation)
        shapes.append(float(shape))
        scales.append(float(scale))
        supports.append(len(class_activations))
        effective_tails.append(tail_count)
    return {
        "mean_activations": np.stack(means),
        "weibull_shape": np.asarray(shapes, dtype=np.float64),
        "weibull_scale": np.asarray(scales, dtype=np.float64),
        "correct_training_support": np.asarray(supports, dtype=np.int64),
        "tail_support": np.asarray(effective_tails, dtype=np.int64),
        "alpha": min(alpha, class_count),
    }


def openmax_probabilities(logits: np.ndarray, references: dict[str, Any]) -> np.ndarray:
    """Return OpenMax probabilities with the unknown class in the final column."""
    logits = np.asarray(logits, dtype=np.float64)
    means = np.asarray(references["mean_activations"], dtype=np.float64)
    shapes = np.asarray(references["weibull_shape"], dtype=np.float64)
    scales = np.asarray(references["weibull_scale"], dtype=np.float64)
    alpha = int(references["alpha"])
    if (
        logits.ndim != 2
        or logits.shape[1] != means.shape[0]
        or means.ndim != 2
        or means.shape[1] != logits.shape[1]
        or shapes.shape != (logits.shape[1],)
        or scales.shape != (logits.shape[1],)
        or not np.isfinite(logits).all()
        or not np.isfinite(means).all()
        or np.any(shapes <= 0)
        or np.any(scales <= 0)
        or alpha < 1
    ):
        raise ValueError("OpenMax logits and fitted references are incompatible or invalid")
    activations = np.maximum(logits, 0.0)
    revised = activations.copy()
    unknown_activation = np.zeros(logits.shape[0], dtype=np.float64)
    for row_index, activation in enumerate(activations):
        top = np.argsort(activation)[::-1][:alpha]
        distances = np.linalg.norm(means - activation[None, :], axis=1)
        weibull_weight = weibull_min.cdf(distances, shapes, loc=0.0, scale=scales)
        for rank, class_index in enumerate(top):
            rank_weight = (alpha - rank) / alpha
            removed = activation[class_index] * weibull_weight[class_index] * rank_weight
            revised[row_index, class_index] -= removed
            unknown_activation[row_index] += removed
    recalibrated = np.concatenate((revised, unknown_activation[:, None]), axis=1)
    return softmax(recalibrated, axis=1)


def threshold_from_known_validation(scores: np.ndarray, *, false_rejection_rate: float=0.05) -> dict[str, float]:
    scores=np.asarray(scores,dtype=np.float64)
    if scores.ndim!=1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Known validation scores must be a non-empty finite vector")
    if not 0<=false_rejection_rate<1:
        raise ValueError("false_rejection_rate must be in [0, 1)")
    threshold=float(np.quantile(scores,1-false_rejection_rate,method="higher"))
    observed=float(np.mean(scores>threshold))
    return {"threshold":threshold,"target_known_false_rejection_rate":float(false_rejection_rate),"observed_validation_false_rejection_rate":observed}


def threshold_from_open_validation(known_scores: np.ndarray, unknown_scores_: np.ndarray) -> dict[str, float]:
    """Choose a rejection threshold on disjoint known/unknown validation data.

    Maximizes validation balanced accuracy. Ties prefer the threshold with the
    lower known false-rejection rate, then the higher threshold. Test scores
    must never be passed to this function.
    """
    known=np.asarray(known_scores,dtype=np.float64)
    unknown=np.asarray(unknown_scores_,dtype=np.float64)
    if known.ndim!=1 or unknown.ndim!=1 or not known.size or not unknown.size:
        raise ValueError("Known and unknown validation scores must both be non-empty vectors")
    if not np.isfinite(known).all() or not np.isfinite(unknown).all():
        raise ValueError("Validation scores must be finite")
    candidates=np.unique(np.concatenate((known,unknown)))
    candidates=np.concatenate(([np.nextafter(candidates[0],-np.inf)],candidates))
    scored=[]
    for threshold in candidates:
        known_frr=float(np.mean(known>threshold))
        unknown_recall=float(np.mean(unknown>threshold))
        balanced=float(((1.0-known_frr)+unknown_recall)/2.0)
        scored.append((balanced,-known_frr,float(threshold),known_frr,unknown_recall))
    balanced,_,threshold,known_frr,unknown_recall=max(scored)
    return {"threshold":threshold,"validation_balanced_accuracy":balanced,"validation_known_false_rejection_rate":known_frr,"validation_unknown_rejection_recall":unknown_recall,"selection":"maximum validation balanced accuracy; ties minimize known false rejection"}


def open_set_metrics(
    known_scores: np.ndarray,
    unknown_scores_: np.ndarray,
    *,
    threshold: float,
    known_correct: np.ndarray | None = None,
) -> dict[str, Any]:
    known=np.asarray(known_scores,dtype=np.float64); unknown=np.asarray(unknown_scores_,dtype=np.float64)
    if known.ndim!=1 or unknown.ndim!=1 or not known.size or not unknown.size:
        raise ValueError("Known and unknown test scores must both be non-empty vectors")
    if not np.isfinite(known).all() or not np.isfinite(unknown).all():
        raise ValueError("Open-set scores must be finite")
    y_true=np.concatenate((np.zeros(known.size,dtype=np.int8),np.ones(unknown.size,dtype=np.int8)))
    scores=np.concatenate((known,unknown))
    fpr,tpr,_=roc_curve(y_true,scores)
    eligible=np.flatnonzero(tpr>=0.95)
    result: dict[str, Any] = {"unknown_auroc":float(roc_auc_score(y_true,scores)),"unknown_aupr":float(average_precision_score(y_true,scores)),"fpr_at_95_unknown_tpr":float(fpr[eligible[0]]) if eligible.size else 1.0,"known_false_rejection_rate":float(np.mean(known>threshold)),"unknown_rejection_recall":float(np.mean(unknown>threshold))}
    if known_correct is not None:
        correct=np.asarray(known_correct,dtype=bool)
        if correct.shape!=known.shape:
            raise ValueError("known_correct must align with known validation/test scores")
        candidates=np.unique(np.concatenate((known,unknown)))
        candidates=np.concatenate(([np.nextafter(candidates[0],-np.inf)],candidates))
        if candidates.size>257:
            candidates=candidates[np.unique(np.linspace(0,candidates.size-1,257,dtype=np.int64))]
        oscr_points=[]; risk_coverage=[]
        for cutoff in candidates:
            accepted_known=known<=cutoff
            accepted_unknown=unknown<=cutoff
            oscr_points.append({"false_positive_rate":float(np.mean(accepted_unknown)),"correct_classification_rate":float(np.mean(accepted_known&correct))})
            coverage=float(np.mean(accepted_known))
            selected=correct[accepted_known]
            risk_coverage.append({"coverage":coverage,"risk":float(1.0-selected.mean()) if selected.size else 0.0})
        oscr_points.sort(key=lambda point:(point["false_positive_rate"],point["correct_classification_rate"]))
        xs=np.asarray([point["false_positive_rate"] for point in oscr_points],dtype=np.float64)
        ys=np.asarray([point["correct_classification_rate"] for point in oscr_points],dtype=np.float64)
        result["oscr_auc"]=float(np.sum((ys[1:]+ys[:-1])*np.diff(xs)*0.5))
        result["oscr_curve"]=oscr_points
        result["risk_coverage_curve"]=risk_coverage
    return result

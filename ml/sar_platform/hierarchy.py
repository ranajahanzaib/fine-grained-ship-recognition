"""Mask-aware hierarchical losses and taxonomy-consistent decoding."""
from __future__ import annotations
from typing import Any


def parent_conditioned_probabilities(
    category_probabilities: Any,
    subcategory_logits: Any,
    subcategory_parent_indices: Any,
    parent_temperatures: Any,
) -> Any:
    """Return joint child probabilities from calibrated parent-conditional heads."""
    import numpy as np
    from scipy.special import softmax

    categories = np.asarray(category_probabilities, dtype=np.float64)
    logits = np.asarray(subcategory_logits, dtype=np.float64)
    parents = np.asarray(subcategory_parent_indices, dtype=np.int64)
    temperatures = np.asarray(parent_temperatures, dtype=np.float64)
    if categories.ndim != 2 or logits.ndim != 2 or categories.shape[0] != logits.shape[0]:
        raise ValueError("Category probabilities and subtype logits must be two-dimensional with equal batch size")
    if parents.shape != (logits.shape[1],) or temperatures.shape != (categories.shape[1],):
        raise ValueError("Parent mapping and temperature widths must match model outputs")
    if parents.size and (parents.min() < 0 or parents.max() >= categories.shape[1]):
        raise ValueError("Every subtype must map to a valid parent category")
    if not np.isfinite(categories).all() or not np.isfinite(logits).all() or not np.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError("Probabilities, logits, and temperatures must be finite; temperatures must be positive")
    probabilities = np.zeros_like(logits)
    for parent in range(categories.shape[1]):
        children = parents == parent
        if not children.any():
            raise ValueError("Every parent category must have at least one subtype")
        conditional = softmax(logits[:, children] / temperatures[parent], axis=1)
        probabilities[:, children] = conditional * categories[:, parent, None]
    return probabilities


def hierarchical_loss(
    object_logits: Any,
    category_logits: Any,
    subcategory_logits: Any,
    object_targets: Any,
    category_targets: Any,
    subcategory_targets: Any,
    subcategory_parent_indices: Any,
    *,
    weights: tuple[float,float,float,float]=(1.0,1.0,1.0,0.1),
    class_weights: tuple[Any|None,Any|None,Any|None]=(None,None,None),
    parent_conditioned: bool = False,
) -> dict[str,Any]:
    """Compute masked head losses and parent-marginal consistency.

    Targets use -1 for unavailable or inapplicable labels. Parent indices map
    each subcategory logit column to its category logit column.
    """
    import torch
    import torch.nn.functional as F
    if len(weights)!=4 or any(weight<0 for weight in weights):
        raise ValueError("weights must contain four non-negative values")
    batch=object_logits.shape[0]
    tensors=(category_logits,subcategory_logits,object_targets,category_targets,subcategory_targets)
    if any(tensor.shape[0]!=batch for tensor in tensors):
        raise ValueError("All logits and targets must have the same batch dimension")
    parents=torch.as_tensor(subcategory_parent_indices,dtype=torch.long,device=subcategory_logits.device)
    if parents.ndim!=1 or parents.numel()!=subcategory_logits.shape[1]:
        raise ValueError("Every subcategory output must map to one parent category")
    if parents.numel() and (parents.min()<0 or parents.max()>=category_logits.shape[1]):
        raise ValueError("Parent category index is out of range")

    if len(class_weights)!=3:
        raise ValueError("class_weights must contain weights for object, category, and subcategory heads")

    def masked_ce(logits: Any, targets: Any, class_weight: Any|None):
        targets=targets.to(device=logits.device,dtype=torch.long)
        mask=targets>=0
        if not mask.any(): return logits.sum()*0.0
        if (targets[mask]>=logits.shape[1]).any(): raise ValueError("Target index exceeds its head width")
        weight=None if class_weight is None else torch.as_tensor(class_weight,dtype=logits.dtype,device=logits.device)
        if weight is not None and weight.shape!=(logits.shape[1],): raise ValueError("Class weights must match the corresponding head width")
        return F.cross_entropy(logits[mask],targets[mask],weight=weight)

    object_loss=masked_ce(object_logits,object_targets,class_weights[0])
    category_loss=masked_ce(category_logits,category_targets,class_weights[1])
    subcategory_targets=subcategory_targets.to(device=subcategory_logits.device,dtype=torch.long)
    category_targets=category_targets.to(device=subcategory_logits.device,dtype=torch.long)
    subtype_mask=subcategory_targets>=0
    if subtype_mask.any():
        if (subcategory_targets[subtype_mask]>=subcategory_logits.shape[1]).any():
            raise ValueError("Target index exceeds its head width")
        target_parents=parents[subcategory_targets[subtype_mask]]
        known_categories=category_targets[subtype_mask]
        if ((known_categories>=0)&(known_categories!=target_parents)).any():
            raise ValueError("A subcategory target is incompatible with its category target")
        conditioned_parents=torch.where(known_categories>=0,known_categories,target_parents)
        conditioned_logits=subcategory_logits[subtype_mask].masked_fill(
            parents.unsqueeze(0)!=conditioned_parents.unsqueeze(1),float("-inf")
        )
        subtype_weights=class_weights[2]
        subtype_weights=None if subtype_weights is None else torch.as_tensor(subtype_weights,dtype=subcategory_logits.dtype,device=subcategory_logits.device)
        if subtype_weights is not None and subtype_weights.shape!=(subcategory_logits.shape[1],):
            raise ValueError("Class weights must match the subcategory head width")
        subcategory_loss=F.cross_entropy(conditioned_logits,subcategory_targets[subtype_mask],weight=subtype_weights)
    else:
        subcategory_loss=subcategory_logits.sum()*0.0
    category_probabilities=category_logits.softmax(dim=1)
    if parent_conditioned:
        # The joint hierarchy is structurally normalized as P(parent) × P(child|parent).
        consistency=category_logits.sum()*0.0
    else:
        subcategory_probabilities=subcategory_logits.softmax(dim=1)
        parent_marginals=torch.zeros_like(category_probabilities)
        parent_marginals.scatter_add_(1,parents.unsqueeze(0).expand(batch,-1),subcategory_probabilities)
        ship_mask=object_targets.to(device=category_logits.device,dtype=torch.long)==1
        consistency=F.mse_loss(category_probabilities[ship_mask],parent_marginals[ship_mask]) if ship_mask.any() else category_logits.sum()*0.0
    total=weights[0]*object_loss+weights[1]*category_loss+weights[2]*subcategory_loss+weights[3]*consistency
    return {"total":total,"object":object_loss,"category":category_loss,"subcategory":subcategory_loss,"consistency":consistency}


def decode_hierarchy(
    category_probabilities: Any,
    subcategory_probabilities: Any,
    subcategory_parent_indices: Any,
    *,
    min_subcategory_confidence: float=0.0,
) -> list[dict[str,int|float|None|str]]:
    """Choose a child within the predicted parent and fall back when confidence is low.

    The child confidence is conditional on the selected parent: compatible class
    probabilities are renormalized to sum to one before selection.
    """
    import numpy as np
    category=np.asarray(category_probabilities,dtype=np.float64)
    subcategory=np.asarray(subcategory_probabilities,dtype=np.float64)
    parents=np.asarray(subcategory_parent_indices,dtype=np.int64)
    if category.ndim!=2 or subcategory.ndim!=2 or category.shape[0]!=subcategory.shape[0]:
        raise ValueError("Probability arrays must be two-dimensional with equal batch size")
    if parents.shape!=(subcategory.shape[1],) or (parents.size and (parents.min()<0 or parents.max()>=category.shape[1])):
        raise ValueError("Every subcategory must map to a valid parent category")
    if not 0<=min_subcategory_confidence<=1:
        raise ValueError("min_subcategory_confidence must be in [0, 1]")
    decoded=[]
    for cat_probs,sub_probs in zip(category,subcategory):
        cat=int(cat_probs.argmax())
        compatible=np.flatnonzero(parents==cat)
        if not compatible.size:
            decoded.append({"category_index":cat,"subcategory_index":None,"resolution":"category"})
            continue
        compatible_probabilities=sub_probs[compatible]
        compatible_total=float(compatible_probabilities.sum())
        if not np.isfinite(compatible_total) or compatible_total<=0:
            decoded.append({"category_index":cat,"subcategory_index":None,"resolution":"category"})
            continue
        conditional=compatible_probabilities/compatible_total
        chosen_position=int(np.argmax(conditional))
        chosen=int(compatible[chosen_position])
        confidence=float(conditional[chosen_position])
        if confidence<min_subcategory_confidence:
            decoded.append({"category_index":cat,"subcategory_index":None,"resolution":"category"})
        else:
            decoded.append({"category_index":cat,"subcategory_index":chosen,"resolution":"subcategory","subcategory_confidence":confidence})
    return decoded

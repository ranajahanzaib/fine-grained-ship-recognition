"""Model constructors shared by training, export, analysis, and inference."""
from __future__ import annotations

from typing import Any


def _small_sar_modules() -> tuple[Any, Any]:
    import torch.nn as nn

    class SmallSarEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 24, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(24), nn.GELU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
                nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
                nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            )
            self.num_features = 128
            self.pool = nn.AdaptiveAvgPool2d(1)

        def forward_features(self, values: Any) -> Any:
            return self.features(values)

        def forward(self, values: Any) -> Any:
            return self.pool(self.forward_features(values)).flatten(1)

    class SmallSarClassifier(nn.Module):
        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.encoder = SmallSarEncoder()
            self.num_features = self.encoder.num_features
            self.classifier = nn.Linear(self.num_features, num_classes)
            self.pool = nn.AdaptiveAvgPool2d(1)

        def forward_features(self, values: Any) -> Any:
            return self.encoder.forward_features(values)

        def forward_head(self, features: Any, pre_logits: bool = False) -> Any:
            pooled = self.pool(features).flatten(1)
            return pooled if pre_logits else self.classifier(pooled)

        def forward(self, values: Any) -> Any:
            return self.forward_head(self.forward_features(values))

    return SmallSarEncoder, SmallSarClassifier


def create_flat_model(architecture: str, *, num_classes: int, pretrained: bool = False) -> Any:
    """Create a registered timm model or the platform's single-channel CNN."""
    if architecture == "sar_small_cnn":
        if pretrained:
            raise ValueError("sar_small_cnn has no pretrained weights")
        _, classifier = _small_sar_modules()
        return classifier(num_classes)
    import timm
    return timm.create_model(architecture, pretrained=pretrained, num_classes=num_classes, in_chans=1)


def create_feature_encoder(architecture: str, *, pretrained: bool = False) -> Any:
    """Create a pooled feature encoder for hierarchical prediction heads."""
    if architecture == "sar_small_cnn":
        if pretrained:
            raise ValueError("sar_small_cnn has no pretrained weights")
        encoder, _ = _small_sar_modules()
        return encoder()
    import timm
    return timm.create_model(architecture, pretrained=pretrained, in_chans=1, num_classes=0, global_pool="avg")


def create_hierarchical_model(
    architecture: str,
    *,
    category_count: int,
    subcategory_count: int,
    pretrained: bool = False,
    parent_indices: list[int] | None = None,
    parent_conditioned: bool = False,
) -> Any:
    """Recreate the shared-encoder hierarchy used by training and inference.

    Parent-conditioned checkpoints have one subtype projection per category.
    The outputs are concatenated in taxonomy order for a stable ONNX tensor;
    training and decoding normalize only within each parent's child range.
    ``parent_conditioned=False`` keeps older checkpoints loadable.
    """
    import torch
    from torch import nn

    if category_count < 2 or subcategory_count < 2:
        raise ValueError("Hierarchical heads need at least two categories and subcategories")
    if parent_conditioned:
        if parent_indices is None or len(parent_indices) != subcategory_count:
            raise ValueError("Parent-conditioned subtype heads require one parent index per child")
        if any(parent < 0 or parent >= category_count for parent in parent_indices):
            raise ValueError("Subtype parent index is outside the category range")
        counts = [parent_indices.count(index) for index in range(category_count)]
        if any(count == 0 for count in counts):
            raise ValueError("Every parent-conditioned category must have at least one child")

    class MultiHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = create_feature_encoder(architecture, pretrained=pretrained)
            width = int(self.encoder.num_features)
            self.object_head = nn.Linear(width, 2)
            self.category_head = nn.Linear(width, category_count)
            if parent_conditioned:
                assert parent_indices is not None
                self.subcategory_heads = nn.ModuleList(
                    nn.Linear(width, parent_indices.count(parent))
                    for parent in range(category_count)
                )
            else:
                self.subcategory_head = nn.Linear(width, subcategory_count)

        def forward(self, values: Any) -> tuple[Any, Any, Any]:
            features = self.encoder(values)
            subcategory_logits = (
                torch.cat([head(features) for head in self.subcategory_heads], dim=1)
                if parent_conditioned
                else self.subcategory_head(features)
            )
            return self.object_head(features), self.category_head(features), subcategory_logits

    return MultiHeadModel()

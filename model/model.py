"""Model architecture for LeafGuard.

EfficientNet-B0 backbone (ImageNet pretrained) with a 39-class linear head,
matching the PlantVillage disease taxonomy.
"""

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

NUM_CLASSES = 39


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build an EfficientNet-B0 classifier for leaf disease detection.

    Args:
        num_classes: Number of output classes (39 for PlantVillage).
        pretrained: Whether to load ImageNet-pretrained backbone weights.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model

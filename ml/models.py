"""
AeroVision AI - Model Registry and Neural Architectures (Phase B)
Implements ResNet50, VGG16, and EfficientNet-B0 with custom classification heads,
dropout regularization, and Grad-CAM layer hooks according to PRD §10 & §14.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    ResNet50_Weights,
    VGG16_Weights,
    EfficientNet_B0_Weights
)

SUPPORTED_ARCHITECTURES = ["ResNet50", "VGG16", "EfficientNet-B0"]

# Normalization mapping for standard inputs
NORMALIZATION_DEFAULTS = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "input_size": (224, 224)
}


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.4
) -> nn.Module:
    """
    Constructs requested neural network architecture with custom classification head.
    Standardizes on input resolution 224x224.
    """
    arch_norm = architecture.replace("_", "-")

    if arch_norm.lower() == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        model.architecture_name = "ResNet50"

    elif arch_norm.lower() == "vgg16":
        weights = VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        model.architecture_name = "VGG16"

    elif arch_norm.lower() in ("efficientnet-b0", "efficientnet_b0"):
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        model.architecture_name = "EfficientNet-B0"

    else:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Supported choices: {SUPPORTED_ARCHITECTURES}"
        )

    return model


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """
    Returns the designated convolutional target layer for Grad-CAM generation (PRD §14.1):
    - ResNet50: final residual block (`layer4[-1]`)
    - VGG16: final convolutional feature block (`features[28]`)
    - EfficientNet-B0: final feature block (`features[-1]`)
    """
    arch_norm = architecture.replace("_", "-").lower()

    if arch_norm == "resnet50":
        return model.layer4[-1]
    elif arch_norm == "vgg16":
        # In torchvision VGG16, features[28] is the last Conv2d layer
        return model.features[28]
    elif arch_norm in ("efficientnet-b0", "efficientnet_b0"):
        return model.features[-1]
    else:
        raise ValueError(f"Unknown architecture for Grad-CAM target layer: {architecture}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Calculate total and trainable parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params
    }


def estimate_model_size_mb(model: nn.Module) -> float:
    """Estimate model parameter size in Megabytes."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / (1024 * 1024)
    return round(size_mb, 2)


if __name__ == "__main__":
    for arch in SUPPORTED_ARCHITECTURES:
        m = build_model(arch, num_classes=21, pretrained=False)
        params = count_parameters(m)
        size_mb = estimate_model_size_mb(m)
        layer = get_gradcam_target_layer(m, arch)
        print(f"[{arch}] Params: {params['total']:,} ({size_mb} MB) | Grad-CAM Layer: {type(layer).__name__}")


"""Tests for Kaggle modern architectures (ConvNeXt V2-Tiny, MedViT V2, MobileNetV4, DINOv3) and MedCAM."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.explainability.medcam_xai import generate_medcam_map
from src.models.cnn import build_custom_cnn
from src.models.kaggle_models import build_kaggle_model, list_kaggle_models
from src.models.medvit_v2 import DilatedNeighborhoodAttention2d, KANLinear


@pytest.mark.parametrize("model_name", list_kaggle_models())
def test_kaggle_model_forward_backward_and_freeze(model_name: str) -> None:
    model = build_kaggle_model(
        model_name=model_name,
        num_classes=4,
        in_channels=3,
        pretrained=False,
        dropout=0.1,
        freeze_backbone=False,
    )
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    assert not any(isinstance(m, nn.Softmax) for m in model.modules())

    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 3], dtype=torch.long))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)

    frozen_model = build_kaggle_model(
        model_name=model_name,
        num_classes=4,
        in_channels=3,
        pretrained=False,
        freeze_backbone=True,
    )
    total_params = sum(p.numel() for p in frozen_model.parameters())
    trainable_params = sum(p.numel() for p in frozen_model.parameters() if p.requires_grad)
    assert 0 < trainable_params < total_params


def test_architecture_specific_components() -> None:
    convnext_v2 = build_kaggle_model("convnextv2_tiny", num_classes=4, in_channels=3, pretrained=False)
    grn_modules = [
        mod
        for _, mod in convnext_v2.named_modules()
        if "globalresponsenorm" in type(mod).__name__.lower() or "grn" in type(mod).__name__.lower()
    ]
    assert len(grn_modules) > 0, "ConvNeXt V2-Tiny must include Global Response Normalization modules."

    medvit = build_kaggle_model("medvit_v2", num_classes=4, in_channels=3, pretrained=False)
    assert any(isinstance(mod, KANLinear) for mod in medvit.modules())
    assert any(isinstance(mod, DilatedNeighborhoodAttention2d) for mod in medvit.modules())


@pytest.mark.parametrize(
    "model_name,in_channels",
    [
        ("convnextv2_tiny", 3),
        ("medvit_v2", 3),
        ("mobilenetv4_conv_medium", 3),
        ("dinov3_convnext_tiny", 3),
        ("cnn", 1),
    ],
)
def test_medcam_end_to_end_across_models(model_name: str, in_channels: int) -> None:
    if model_name == "cnn":
        model: nn.Module = build_custom_cnn(num_classes=4, in_channels=1)
    else:
        model = build_kaggle_model(
            model_name=model_name,
            num_classes=4,
            in_channels=in_channels,
            pretrained=False,
            freeze_backbone=True,
        )

    x = torch.randn(1, in_channels, 224, 224)
    res = generate_medcam_map(model=model, model_name=model_name, input_tensor=x, backend="gcam")
    heatmap = res["heatmap"]
    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert 0 <= res["pred_class"] < 4
    assert 0.0 <= res["pred_prob"] <= 1.0

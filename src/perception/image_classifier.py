"""CNN inference for ordinary screenshots vs GTNH server screenshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _torch() -> Any:
    import torch

    return torch


def build_mobilenet(*, num_classes: int, pretrained: bool) -> Any:
    from torchvision import models

    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = __import__("torch").nn.Linear(input_features, num_classes)
    return model


def build_tiny_cnn(*, num_classes: int) -> Any:
    torch = _torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
        nn.BatchNorm2d(24),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 48, kernel_size=3, padding=1),
        nn.BatchNorm2d(48),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(48, 96, kernel_size=3, padding=1),
        nn.BatchNorm2d(96),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(96, 160, kernel_size=3, padding=1),
        nn.BatchNorm2d(160),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(0.25),
        nn.Linear(160, num_classes),
    )


def build_screenshot_model(
    *, architecture: str, num_classes: int, pretrained: bool
) -> Any:
    if architecture == "tiny_cnn":
        return build_tiny_cnn(num_classes=num_classes)
    if architecture == "mobilenet_v3_small":
        return build_mobilenet(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported image classifier: {architecture}")


def load_image_classifier(path: str | Path) -> dict[str, Any]:
    torch = _torch()
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    architecture = str(checkpoint.get("architecture", "mobilenet_v3_small"))
    model = build_screenshot_model(
        architecture=architecture,
        num_classes=len(checkpoint["classes"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return {
        "model": model,
        "classes": list(checkpoint["classes"]),
        "image_size": int(checkpoint.get("image_size", 224)),
        "confidence_threshold": float(
            checkpoint.get("confidence_threshold", 0.85)
        ),
        "uncertainty_margin": float(checkpoint.get("uncertainty_margin", 0.15)),
        "architecture": architecture,
    }


def predict_image(payload: dict[str, Any], path: str | Path) -> dict[str, Any]:
    from PIL import Image
    from torchvision import transforms

    torch = _torch()
    size = payload["image_size"]
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    with Image.open(path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(payload["model"](tensor), dim=1)[0]
    values = [float(value) for value in probabilities.tolist()]
    ranked = sorted(
        zip(payload["classes"], values),
        key=lambda item: item[1],
        reverse=True,
    )
    label, confidence = ranked[0]
    margin = confidence - ranked[1][1] if len(ranked) > 1 else 1.0
    uncertain = (
        confidence < payload["confidence_threshold"]
        or margin < payload["uncertainty_margin"]
    )
    return {
        "label": label,
        "confidence": round(confidence, 6),
        "margin": round(margin, 6),
        "uncertain": uncertain,
        "probabilities": {
            class_name: round(probability, 6)
            for class_name, probability in zip(payload["classes"], values)
        },
    }

"""Fine-tune MobileNetV3 for ordinary vs GTNH server screenshots."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.image_classifier import build_screenshot_model  # noqa: E402


def split_indices(
    targets: list[int], validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {}
    for index, target in enumerate(targets):
        by_class.setdefault(target, []).append(index)
    generator = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for indices in by_class.values():
        generator.shuffle(indices)
        validation_count = max(1, round(len(indices) * validation_fraction))
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])
    return train_indices, validation_indices


def deduplicate_samples(dataset) -> tuple[int, int]:
    """Keep one sample per image hash and exclude cross-label conflicts."""
    by_hash: dict[str, list[tuple[str, int, str]]] = {}
    for path, target in dataset.samples:
        filename = Path(path).name
        image_hash = (
            Path(filename).stem.split("__", 1)[1].lower()
            if "__" in filename
            else filename.lower()
        )
        by_hash.setdefault(image_hash, []).append((path, target, filename))

    kept: list[tuple[str, int]] = []
    duplicate_counts = 0
    conflict_counts = 0
    for samples in by_hash.values():
        labels = {target for _, target, _ in samples}
        if len(labels) > 1:
            conflict_counts += len(samples)
            continue
        kept.append((samples[0][0], samples[0][1]))
        duplicate_counts += len(samples) - 1
    dataset.samples = kept
    dataset.targets = [target for _, target in kept]
    if hasattr(dataset, "imgs"):
        dataset.imgs = kept
    return duplicate_counts, conflict_counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "image_review" / "confirmed",
        help=(
            "ImageFolder root with private_dimension/, minecraft_other/, "
            "and not_minecraft/"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "gtnh_screenshot_classifier.pt",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--architecture",
        choices=["tiny_cnn", "mobilenet_v3_small"],
        default="tiny_cnn",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use downloaded ImageNet weights when available",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.85)
    parser.add_argument("--uncertainty-margin", type=float, default=0.15)
    parser.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    if not args.dataset.is_dir():
        parser.error(f"Dataset directory does not exist: {args.dataset}")
    if args.pretrained and args.architecture != "mobilenet_v3_small":
        parser.error("--pretrained is only supported for mobilenet_v3_small")
    image_size = 128 if args.architecture == "tiny_cnn" else 224
    training_transform = transforms.Compose(
        [
            transforms.Resize((image_size + 24, image_size + 24)),
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    class ReviewImageFolder(datasets.ImageFolder):
        def find_classes(self, directory: str):
            classes = [
                entry.name
                for entry in os.scandir(directory)
                if entry.is_dir()
                and any(
                    path.is_file()
                    for path in Path(entry.path).rglob("*")
                )
            ]
            classes.sort()
            if not classes:
                raise FileNotFoundError(f"No images found in {directory}")
            return classes, {name: index for index, name in enumerate(classes)}

    train_dataset = ReviewImageFolder(args.dataset, transform=training_transform)
    validation_dataset = ReviewImageFolder(
        args.dataset, transform=validation_transform
    )
    duplicate_counts, conflict_counts = deduplicate_samples(train_dataset)
    deduplicate_samples(validation_dataset)
    allowed_classes = {
        "minecraft_other",
        "not_minecraft",
        "private_dimension",
    }
    if not set(train_dataset.classes).issubset(allowed_classes):
        parser.error(
            "Dataset contains an unsupported class directory: "
            + ", ".join(train_dataset.classes)
        )
    if len(train_dataset.classes) < 2:
        parser.error("At least two non-empty classes are required.")
    if min(
        train_dataset.targets.count(index)
        for index in range(len(train_dataset.classes))
    ) < 2:
        parser.error("Each class must contain at least two images.")
    server_class = (
        "private_dimension"
        if "private_dimension" in train_dataset.classes
        else "minecraft_other"
    )
    train_indices, validation_indices = split_indices(
        train_dataset.targets, args.validation_fraction, args.seed
    )
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(args.device)
    model = build_screenshot_model(
        architecture=args.architecture,
        num_classes=len(train_dataset.classes),
        pretrained=args.pretrained,
    ).to(device)
    if args.pretrained:
        for parameter in model.features.parameters():  # type: ignore[attr-defined]
            parameter.requires_grad = False
        for parameter in model.features[-3:].parameters():  # type: ignore[attr-defined]
            parameter.requires_grad = True

    class_counts = [
        train_dataset.targets.count(index) for index in range(len(train_dataset.classes))
    ]
    total = sum(class_counts)
    weights = torch.tensor(
        [total / (len(class_counts) * count) for count in class_counts],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    best_key = (-1.0, -1.0, -1.0)
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(images)

        model.eval()
        all_predictions: list[int] = []
        all_targets: list[int] = []
        with torch.inference_mode():
            for images, targets in validation_loader:
                images = images.to(device)
                targets = targets.to(device)
                predictions = model(images).argmax(dim=1)
                all_predictions.extend(int(value) for value in predictions.tolist())
                all_targets.extend(int(value) for value in targets.tolist())
        accuracy = sum(
            prediction == target
            for prediction, target in zip(all_predictions, all_targets)
        ) / len(all_targets)
        class_metrics: dict[str, dict[str, float]] = {}
        recalls: list[float] = []
        f1_scores: list[float] = []
        for class_index, class_name in enumerate(train_dataset.classes):
            true_positive = sum(
                prediction == class_index and target == class_index
                for prediction, target in zip(all_predictions, all_targets)
            )
            false_positive = sum(
                prediction == class_index and target != class_index
                for prediction, target in zip(all_predictions, all_targets)
            )
            false_negative = sum(
                prediction != class_index and target == class_index
                for prediction, target in zip(all_predictions, all_targets)
            )
            precision = true_positive / max(true_positive + false_positive, 1)
            recall = true_positive / max(true_positive + false_negative, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            class_metrics[class_name] = {
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }
            recalls.append(recall)
            f1_scores.append(f1)
        macro_f1 = sum(f1_scores) / len(f1_scores)
        balanced_accuracy = sum(recalls) / len(recalls)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss / len(train_indices), 6),
                "validation_accuracy": round(accuracy, 6),
                "validation_balanced_accuracy": round(balanced_accuracy, 6),
                "validation_macro_f1": round(macro_f1, 6),
                "validation_server_f1": class_metrics[server_class]["f1"],
                "validation_server_recall": class_metrics[server_class]["recall"],
            }
        )
        print(json.dumps(history[-1]), flush=True)
        selection_key = (
            macro_f1,
            class_metrics[server_class]["f1"],
            class_metrics[server_class]["recall"],
        )
        if selection_key > best_key:
            best_key = selection_key
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_metrics = {
                "accuracy": round(accuracy, 6),
                "balanced_accuracy": round(balanced_accuracy, 6),
                "macro_f1": round(macro_f1, 6),
                "classes": class_metrics,
            }

    assert best_state is not None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "classes": train_dataset.classes,
            "architecture": args.architecture,
            "image_size": image_size,
            "confidence_threshold": args.confidence_threshold,
            "uncertainty_margin": args.uncertainty_margin,
            "validation_metrics": best_metrics,
            "history": history,
        },
        args.output,
    )
    print(
        json.dumps(
            {
                "model": str(args.output),
                "validation_metrics": best_metrics,
                "train_size": len(train_indices),
                "validation_size": len(validation_indices),
                "duplicate_images_removed": duplicate_counts,
                "conflicting_label_images_excluded": conflict_counts,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

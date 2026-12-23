"""Resolve QQ images, prefilter screenshots, and queue uncertain examples."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.chat_classifier import GTNH_OPEN_AT  # noqa: E402
from src.perception.image_classifier import (  # noqa: E402
    load_image_classifier,
    predict_image,
)
from src.perception.image_review_queue import (  # noqa: E402
    append_unique,
    load_queue,
    review_folders,
    rewrite_queue,
    stage_pending_images,
)
from src.perception.private_dimension_detector import (  # noqa: E402
    assess_private_dimension,
)
from src.perception.qq_image_cache import (  # noqa: E402
    QQImageCacheIndex,
    extract_image_references,
)
from src.perception.screenshot_detector import assess_screenshot  # noqa: E402


def load_records(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT
        / "datasets"
        / "gtnh_qq_REDACTED_QQ_GROUP_binary"
        / "chat_binary_dataset.jsonl",
    )
    parser.add_argument("--group-id", default="REDACTED_QQ_GROUP")
    parser.add_argument(
        "--cache-dir",
        action="append",
        default=[],
        help="QQ cache root; repeat for multiple roots",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            os.getenv(
                "IMAGE_MODEL_PATH",
                ROOT / "models" / "gtnh_screenshot_classifier.pt",
            )
        ),
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=Path(os.getenv("IMAGE_REVIEW_DIR", ROOT / "data" / "image_review")),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Discard generated queues before rebuilding; use only before review starts",
    )
    args = parser.parse_args()

    cache_dirs = args.cache_dir
    if not cache_dirs:
        cache_dirs = [
            part
            for part in os.getenv("QQ_IMAGE_CACHE_DIR", "").split(os.pathsep)
            if part
        ]
    if not cache_dirs:
        parser.error(
            "Provide --cache-dir or set QQ_IMAGE_CACHE_DIR to the QQ image cache."
        )

    records = [
        record
        for record in load_records(args.data)
        if str(record.get("time", "")) >= GTNH_OPEN_AT
    ]
    references = extract_image_references(records, group_id=args.group_id)
    if args.limit:
        references = references[: args.limit]

    cache = QQImageCacheIndex(cache_dirs)
    payload = load_image_classifier(args.model) if args.model.exists() else None
    stats: Counter[str] = Counter()
    pending: list[dict[str, Any]] = []
    classified: list[dict[str, Any]] = []

    for reference in references:
        path = cache.resolve(reference)
        if path is None:
            stats["missing_cache_file"] += 1
            continue
        try:
            assessment = assess_screenshot(path)
        except Exception as exc:
            stats["unreadable_image"] += 1
            pending.append(
                {
                    **reference.as_dict(),
                    "source_path": str(path),
                    "status": "pending",
                    "reason": f"unreadable_image:{type(exc).__name__}",
                    "created_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                }
            )
            continue

        if assessment.is_uncertain:
            stats["screenshot_uncertain"] += 1
            pending.append(
                {
                    **reference.as_dict(),
                    "source_path": str(path),
                    "status": "pending",
                    "reason": "screenshot_uncertain",
                    "screenshot": assessment.as_dict(),
                    "created_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                }
            )
            continue
        if not assessment.is_screenshot:
            stats["not_screenshot"] += 1
            continue

        stats["screenshot_candidate"] += 1
        floor_assessment = assess_private_dimension(path)
        if floor_assessment.is_private_dimension:
            stats["private_dimension_floor_match"] += 1
            classified.append(
                {
                    **reference.as_dict(),
                    "source_path": str(path),
                    "status": "classified",
                    "label": "private_dimension",
                    "reason": "private_dimension_floor_pattern",
                    "screenshot": assessment.as_dict(),
                    "private_dimension": floor_assessment.as_dict(),
                    "created_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                }
            )
            continue

        if payload is None:
            stats["awaiting_image_model"] += 1
            pending.append(
                {
                    **reference.as_dict(),
                    "source_path": str(path),
                    "status": "pending",
                    "reason": "minecraft_image_model_missing",
                    "screenshot": assessment.as_dict(),
                    "private_dimension": floor_assessment.as_dict(),
                    "created_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                }
            )
            continue

        prediction = predict_image(payload, path)
        item = {
            **reference.as_dict(),
            "source_path": str(path),
            "screenshot": assessment.as_dict(),
            "private_dimension": floor_assessment.as_dict(),
            "prediction": prediction,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if prediction["uncertain"]:
            stats["cnn_uncertain"] += 1
            pending.append({**item, "status": "pending", "reason": "cnn_uncertain"})
        elif prediction["label"] == "not_minecraft":
            stats["ignored_not_minecraft"] += 1
        elif prediction["label"] in {"private_dimension", "minecraft_other"}:
            stats["cnn_private_dimension"] += 1
            classified.append({**item, "status": "classified"})
        else:
            stats["minecraft_other_pending_review"] += 1
            pending.append(
                {
                    **item,
                    "status": "pending",
                    "reason": "minecraft_other_manual_review",
                }
            )

    args.review_dir.mkdir(parents=True, exist_ok=True)
    pending_path = args.review_dir / "pending.jsonl"
    classified_path = args.review_dir / "classified.jsonl"
    if args.reset:
        pending_path.unlink(missing_ok=True)
        classified_path.unlink(missing_ok=True)
    added = append_unique(pending_path, pending)
    append_unique(
        classified_path,
        classified,
        key_fields=("message_id", "image_hash", "status"),
    )
    folders = review_folders(args.review_dir)
    queued_items = load_queue(pending_path)
    staged, missing_staged = stage_pending_images(
        queued_items, folders["unconfirmed"]
    )
    rewrite_queue(pending_path, queued_items)
    summary = {
        "images_referenced": len(references),
        "cache_files_indexed": cache.file_count,
        "new_pending": added,
        "stats": dict(stats),
        "pending_queue": str(pending_path),
        "classified_queue": str(classified_path),
        "unconfirmed_dir": str(folders["unconfirmed"]),
        "confirmed_dir": str(folders["confirmed"]),
        "staged_pending_images": staged,
        "staging_sources_missing": missing_staged,
    }
    (args.review_dir / "last_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if added:
        print(
            "MANUAL REVIEW REQUIRED: "
            f"{added} new images are waiting in {pending_path}"
        )


if __name__ == "__main__":
    main()

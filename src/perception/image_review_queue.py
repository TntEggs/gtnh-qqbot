"""JSONL persistence for uncertain image classification results."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

REVIEW_LABELS = ("private_dimension", "minecraft_other", "not_minecraft")
_UNSAFE_FILENAME = re.compile(r"[^0-9A-Za-z_.-]+")


def load_queue(path: str | Path) -> list[dict[str, Any]]:
    queue_path = Path(path)
    if not queue_path.exists():
        return []
    return [
        json.loads(line)
        for line in queue_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_unique(
    path: str | Path,
    items: Iterable[dict[str, Any]],
    *,
    key_fields: tuple[str, ...] = ("message_id", "image_hash"),
) -> int:
    queue_path = Path(path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {
        tuple(str(item.get(field, "")) for field in key_fields)
        for item in load_queue(queue_path)
    }
    added = 0
    with queue_path.open("a", encoding="utf-8") as handle:
        for item in items:
            key = tuple(str(item.get(field, "")) for field in key_fields)
            if key in existing:
                continue
            existing.add(key)
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            added += 1
    return added


def rewrite_queue(path: str | Path, items: Iterable[dict[str, Any]]) -> None:
    queue_path = Path(path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    queue_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def review_folders(root: str | Path) -> dict[str, Path]:
    """Create and return the unconfirmed/confirmed review directories."""
    root_path = Path(root)
    folders = {
        "unconfirmed": root_path / "unconfirmed",
        "confirmed": root_path / "confirmed",
    }
    folders["unconfirmed"].mkdir(parents=True, exist_ok=True)
    folders["confirmed"].mkdir(parents=True, exist_ok=True)
    for label in REVIEW_LABELS:
        (folders["confirmed"] / label).mkdir(parents=True, exist_ok=True)
    return folders


def staged_filename(item: dict[str, Any], source: Path) -> str:
    message_id = _UNSAFE_FILENAME.sub("_", str(item.get("message_id", "unknown")))
    image_hash = _UNSAFE_FILENAME.sub("_", str(item.get("image_hash", "unknown")))
    suffix = source.suffix.lower() or ".img"
    return f"{message_id}__{image_hash}{suffix}"


def stage_pending_images(
    items: list[dict[str, Any]],
    unconfirmed_dir: str | Path,
) -> tuple[int, int]:
    """Copy every pending image into one flat, human-reviewable directory."""
    target_dir = Path(unconfirmed_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    staged = 0
    missing = 0
    for item in items:
        if item.get("status") != "pending":
            continue
        source = Path(str(item.get("source_path", "")))
        if not source.is_file():
            item["stage_error"] = "source_missing"
            missing += 1
            continue
        destination = target_dir / staged_filename(item, source)
        if (
            not destination.exists()
            or destination.stat().st_size != source.stat().st_size
        ):
            shutil.copy2(source, destination)
        item.pop("stage_error", None)
        item["staged_path"] = str(destination)
        staged += 1
    return staged, missing


def confirm_pending_image(
    item: dict[str, Any],
    *,
    label: str,
    confirmed_dir: str | Path,
) -> Path:
    """Move one staged image into its confirmed class and update metadata."""
    if label not in REVIEW_LABELS:
        raise ValueError(f"Unknown review label: {label}")
    source = Path(str(item.get("staged_path") or item.get("source_path", "")))
    if not source.is_file():
        raise FileNotFoundError(f"Staged image does not exist: {source}")
    destination_dir = Path(confirmed_dir) / label
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / staged_filename(item, source)
    if destination.exists():
        source.unlink()
    else:
        shutil.move(str(source), str(destination))
    item["status"] = "confirmed"
    item["review_label"] = label
    item["confirmed_path"] = str(destination)
    item["staged_path"] = str(destination)
    return destination


def parse_staged_filename(path: str | Path) -> tuple[str, str] | None:
    """Return (message_id, image_hash) from a staged image filename."""
    stem = Path(path).stem
    if "__" not in stem:
        return None
    message_id, image_hash = stem.split("__", 1)
    return message_id, image_hash.lower()


def sync_confirmed_items(
    items: list[dict[str, Any]],
    confirmed_dir: str | Path,
) -> tuple[int, int]:
    """Synchronize manually moved confirmed files back into the JSONL queue."""
    lookup = {
        (str(item.get("message_id", "")), str(item.get("image_hash", "")).lower()): item
        for item in items
    }
    synchronized = 0
    unmatched = 0
    for path in Path(confirmed_dir).rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".webp",
            ".bmp",
        }:
            continue
        parsed = parse_staged_filename(path)
        if parsed is None:
            unmatched += 1
            continue
        item = lookup.get(parsed)
        if item is None:
            unmatched += 1
            continue
        item["status"] = "confirmed"
        item["review_label"] = path.parent.name
        item["confirmed_path"] = str(path)
        item["staged_path"] = str(path)
        synchronized += 1
    return synchronized, unmatched


def finalize_remaining_as_negative(
    items: list[dict[str, Any]],
    *,
    unconfirmed_dir: str | Path,
    confirmed_dir: str | Path,
    negative_label: str = "not_minecraft",
) -> tuple[int, int]:
    """Move every remaining unconfirmed image into the negative class."""
    if negative_label not in REVIEW_LABELS:
        raise ValueError(f"Unknown review label: {negative_label}")
    destination_dir = Path(confirmed_dir) / negative_label
    destination_dir.mkdir(parents=True, exist_ok=True)
    lookup = {
        (str(item.get("message_id", "")), str(item.get("image_hash", "")).lower()): item
        for item in items
    }
    moved = 0
    unmatched = 0
    for source in Path(unconfirmed_dir).iterdir():
        if not source.is_file():
            continue
        parsed = parse_staged_filename(source)
        destination = destination_dir / source.name
        if destination.exists():
            source.unlink()
        else:
            shutil.move(str(source), str(destination))
        moved += 1
        item = lookup.get(parsed) if parsed else None
        if item is None:
            unmatched += 1
            continue
        item["status"] = "confirmed"
        item["review_label"] = negative_label
        item["confirmed_path"] = str(destination)
        item["staged_path"] = str(destination)
    return moved, unmatched

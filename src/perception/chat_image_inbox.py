"""Persistent QQ group-image inbox with 30-image review reminders."""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from PIL import Image


@dataclass(frozen=True)
class SavedImage:
    path: str
    sha256: str
    message_id: str
    group_id: str
    saved_at: str


@dataclass(frozen=True)
class ReviewBatchNotice:
    batch_id: str
    image_count: int
    image_paths: tuple[str, ...]
    notification_path: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        returned = asdict(self)
        returned["image_paths"] = list(self.image_paths)
        return returned


@dataclass(frozen=True)
class ImageSaveResult:
    saved: SavedImage | None
    duplicate: bool
    review_batch: ReviewBatchNotice | None


def _now() -> datetime:
    return datetime.now().astimezone()


def _safe_token(value: object, *, fallback: str) -> str:
    token = "".join(character for character in str(value) if character.isalnum())
    return token or fallback


def _image_extension(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
        image_format = (image.format or "").lower()
    return {
        "jpeg": ".jpg",
        "jpg": ".jpg",
        "png": ".png",
        "gif": ".gif",
        "webp": ".webp",
        "bmp": ".bmp",
    }.get(image_format, ".img")


class ChatImageInbox:
    """Save group images and emit one reminder for every review batch."""

    def __init__(
        self,
        root: str | Path,
        *,
        batch_size: int = 30,
        max_image_bytes: int = 20 * 1024 * 1024,
        notifier: Callable[[ReviewBatchNotice], None] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.notifications_dir = self.root / "notifications"
        self.state_path = self.root / "state.json"
        self.manifest_path = self.root / "manifest.jsonl"
        self.batch_size = batch_size
        self.max_image_bytes = max_image_bytes
        self.notifier = notifier
        self._lock = threading.Lock()
        self._known_hashes: set[str] = set()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.notifications_dir.mkdir(parents=True, exist_ok=True)
        self._load_manifest()
        self._state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        default = {
            "batch_sequence": 0,
            "pending_batch_paths": [],
            "pending_batch_metadata": [],
        }
        if not self.state_path.exists():
            return default
        loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        return {**default, **loaded}

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if image_hash := item.get("sha256"):
                self._known_hashes.add(str(image_hash))

    def _write_state(self) -> None:
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.state_path)

    def _write_notice(self, paths: list[str], metadata: list[dict[str, str]]) -> ReviewBatchNotice:
        self._state["batch_sequence"] += 1
        sequence = int(self._state["batch_sequence"])
        created_at = _now()
        batch_id = f"review_{created_at:%Y%m%d_%H%M%S}_{sequence:03d}"
        notification_path = self.notifications_dir / f"{batch_id}.json"
        notice = ReviewBatchNotice(
            batch_id=batch_id,
            image_count=len(paths),
            image_paths=tuple(paths),
            notification_path=str(notification_path),
            created_at=created_at.isoformat(timespec="seconds"),
        )
        notification = {
            **notice.as_dict(),
            "metadata": metadata,
            "status": "pending_review",
        }
        notification_path.write_text(
            json.dumps(notification, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return notice

    def save_bytes(
        self,
        data: bytes,
        *,
        message_id: str,
        group_id: str,
        timestamp: str | None = None,
    ) -> ImageSaveResult:
        """Validate and persist image bytes without accepting non-images."""
        if len(data) > self.max_image_bytes:
            raise ValueError(
                f"Image exceeds {self.max_image_bytes} byte size limit"
            )
        if not data:
            raise ValueError("Image data is empty")
        extension = _image_extension(data)
        if extension == ".img":
            raise ValueError("Unsupported image format")

        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            if digest in self._known_hashes:
                return ImageSaveResult(None, True, None)

            saved_at = timestamp or _now().isoformat(timespec="seconds")
            timestamp_token = (
                saved_at.replace("-", "")
                .replace(":", "")
                .replace("T", "_")
                .replace("+", "_")
                .split(".")[0]
            )
            filename = (
                f"{timestamp_token}_{_safe_token(group_id, fallback='group')}_"
                f"{_safe_token(message_id, fallback='message')}_{digest[:12]}"
                f"{extension}"
            )
            destination = self.images_dir / filename
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(data)
            os.replace(temporary, destination)

            saved = SavedImage(
                path=str(destination),
                sha256=digest,
                message_id=str(message_id),
                group_id=str(group_id),
                saved_at=saved_at,
            )
            manifest_item = {
                **asdict(saved),
                "size_bytes": len(data),
            }
            with self.manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(manifest_item, ensure_ascii=False) + "\n")
            self._known_hashes.add(digest)

            pending_paths = list(self._state["pending_batch_paths"])
            pending_metadata = list(self._state["pending_batch_metadata"])
            pending_paths.append(str(destination))
            pending_metadata.append(
                {
                    "path": str(destination),
                    "message_id": str(message_id),
                    "group_id": str(group_id),
                    "saved_at": saved_at,
                }
            )
            review_batch = None
            if len(pending_paths) >= self.batch_size:
                batch_paths = pending_paths[: self.batch_size]
                batch_metadata = pending_metadata[: self.batch_size]
                pending_paths = pending_paths[self.batch_size :]
                pending_metadata = pending_metadata[self.batch_size :]
                review_batch = self._write_notice(batch_paths, batch_metadata)
            self._state["pending_batch_paths"] = pending_paths
            self._state["pending_batch_metadata"] = pending_metadata
            self._write_state()

        if review_batch is not None and self.notifier is not None:
            self.notifier(review_batch)
        return ImageSaveResult(saved, False, review_batch)

    def save_path(
        self,
        path: str | Path,
        *,
        message_id: str,
        group_id: str,
        timestamp: str | None = None,
    ) -> ImageSaveResult:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        return self.save_bytes(
            source.read_bytes(),
            message_id=message_id,
            group_id=group_id,
            timestamp=timestamp,
        )

    def save_url(
        self,
        url: str,
        *,
        message_id: str,
        group_id: str,
        timestamp: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> ImageSaveResult:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 GTNH-QQBot/0.1"},
        )
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            data = response.read(self.max_image_bytes + 1)
        return self.save_bytes(
            data,
            message_id=message_id,
            group_id=group_id,
            timestamp=timestamp,
        )

    def save_onebot_segments(
        self,
        segments: Iterable[Mapping[str, Any]],
        *,
        message_id: str,
        group_id: str,
        timestamp: str | None = None,
    ) -> list[ImageSaveResult]:
        """Save image segments from a OneBot v11 message list."""
        results: list[ImageSaveResult] = []
        for index, segment in enumerate(segments):
            if segment.get("type") != "image":
                continue
            data = segment.get("data") or {}
            local_path = Path(str(data.get("path") or data.get("file") or ""))
            image_message_id = f"{message_id}_{index}"
            if local_path.is_file():
                results.append(
                    self.save_path(
                        local_path,
                        message_id=image_message_id,
                        group_id=group_id,
                        timestamp=timestamp,
                    )
                )
                continue
            url = str(data.get("url") or "")
            if url:
                results.append(
                    self.save_url(
                        url,
                        message_id=image_message_id,
                        group_id=group_id,
                        timestamp=timestamp,
                    )
                )
        return results

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "root": str(self.root),
                "saved_images": len(self._known_hashes),
                "batch_size": self.batch_size,
                "pending_in_current_batch": len(
                    self._state["pending_batch_paths"]
                ),
                "generated_batches": int(self._state["batch_sequence"]),
            }

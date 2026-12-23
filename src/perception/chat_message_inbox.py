"""Persistent group-message inbox with 30-message review reminders."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class SavedMessage:
    path: str
    message_id: str
    group_id: str
    sender_id: str
    saved_at: str
    text: str
    classification: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MessageBatchNotice:
    batch_id: str
    message_count: int
    message_paths: tuple[str, ...]
    notification_path: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        returned = asdict(self)
        returned["message_paths"] = list(self.message_paths)
        return returned


@dataclass(frozen=True)
class MessageSaveResult:
    saved: SavedMessage | None
    duplicate: bool
    review_batch: MessageBatchNotice | None


def _now() -> datetime:
    return datetime.now().astimezone()


def _safe_token(value: object, *, fallback: str) -> str:
    token = "".join(character for character in str(value) if character.isalnum())
    return token or fallback


class ChatConversationInbox:
    """Save text messages and emit one reminder for every review batch."""

    def __init__(
        self,
        root: str | Path,
        *,
        batch_size: int = 500,
        classifier_payload: Mapping[str, Any] | None = None,
        notifier: Callable[[MessageBatchNotice], None] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.root = Path(root)
        self.messages_dir = self.root / "messages"
        self.notifications_dir = self.root / "notifications"
        self.state_path = self.root / "state.json"
        self.manifest_path = self.root / "manifest.jsonl"
        self.batch_size = batch_size
        self.classifier_payload = classifier_payload
        self.notifier = notifier
        self._lock = threading.Lock()
        self._known_message_ids: set[str] = set()
        self.messages_dir.mkdir(parents=True, exist_ok=True)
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
            if message_id := item.get("message_id"):
                self._known_message_ids.add(str(message_id))

    def _write_state(self) -> None:
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.state_path)

    def _write_notice(
        self,
        paths: list[str],
        metadata: list[dict[str, str]],
    ) -> MessageBatchNotice:
        self._state["batch_sequence"] += 1
        sequence = int(self._state["batch_sequence"])
        created_at = _now()
        batch_id = f"messages_{created_at:%Y%m%d_%H%M%S}_{sequence:03d}"
        notification_path = self.notifications_dir / f"{batch_id}.json"
        notice = MessageBatchNotice(
            batch_id=batch_id,
            message_count=len(paths),
            message_paths=tuple(paths),
            notification_path=str(notification_path),
            created_at=created_at.isoformat(timespec="seconds"),
        )
        notification_path.write_text(
            json.dumps(
                {
                    **notice.as_dict(),
                    "metadata": metadata,
                    "status": "pending_review",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return notice

    def save_text(
        self,
        text: str,
        *,
        message_id: str,
        group_id: str,
        sender_id: str = "",
        timestamp: str | None = None,
        context_before: Sequence[str] | None = None,
    ) -> MessageSaveResult:
        normalized = text.strip()
        if not normalized:
            raise ValueError("Message text is empty")
        message_token = str(message_id)

        with self._lock:
            if message_token in self._known_message_ids:
                return MessageSaveResult(None, True, None)

            saved_at = timestamp or _now().isoformat(timespec="seconds")
            timestamp_token = (
                saved_at.replace("-", "")
                .replace(":", "")
                .replace("T", "_")
                .replace("+", "_")
                .split(".")[0]
            )
            text_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
            filename = (
                f"{timestamp_token}_{_safe_token(group_id, fallback='group')}_"
                f"{_safe_token(message_token, fallback='message')}_{text_hash}.json"
            )
            destination = self.messages_dir / filename

            classification = None
            if self.classifier_payload is not None:
                from src.perception.chat_classifier import predict_text

                classification = predict_text(
                    self.classifier_payload,
                    normalized,
                    context_before,
                )

            saved = SavedMessage(
                path=str(destination),
                message_id=message_token,
                group_id=str(group_id),
                sender_id=str(sender_id),
                saved_at=saved_at,
                text=normalized,
                classification=classification,
            )
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(saved.as_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, destination)

            with self.manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(saved.as_dict(), ensure_ascii=False) + "\n")
            self._known_message_ids.add(message_token)

            pending_paths = list(self._state["pending_batch_paths"])
            pending_metadata = list(self._state["pending_batch_metadata"])
            pending_paths.append(str(destination))
            pending_metadata.append(
                {
                    "path": str(destination),
                    "message_id": message_token,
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
        return MessageSaveResult(saved, False, review_batch)

    def save_onebot_message(
        self,
        segments: Iterable[Mapping[str, Any]],
        *,
        message_id: str,
        group_id: str,
        sender_id: str = "",
        timestamp: str | None = None,
        context_before: Sequence[str] | None = None,
    ) -> MessageSaveResult:
        parts: list[str] = []
        for segment in segments:
            segment_type = segment.get("type")
            data = segment.get("data") or {}
            if segment_type == "text":
                parts.append(str(data.get("text") or ""))
            elif segment_type == "image":
                parts.append("[图片]")
            elif segment_type == "face":
                parts.append("[表情]")
            elif segment_type == "at":
                parts.append("@")
        text = " ".join(part for part in parts if part).strip()
        if not text:
            return MessageSaveResult(None, True, None)
        return self.save_text(
            text,
            message_id=message_id,
            group_id=group_id,
            sender_id=sender_id,
            timestamp=timestamp,
            context_before=context_before,
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "root": str(self.root),
                "saved_messages": len(self._known_message_ids),
                "batch_size": self.batch_size,
                "pending_in_current_batch": len(
                    self._state["pending_batch_paths"]
                ),
                "generated_batches": int(self._state["batch_sequence"]),
            }

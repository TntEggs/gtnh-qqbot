"""Text normalization and inference helpers for the chat classifier."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib

DAILY_CHAT = "daily_chat"
GTNH_SERVER_ISSUE = "gtnh_server_issue"
LABELS = (DAILY_CHAT, GTNH_SERVER_ISSUE)

# The group switched its shared server to GTNH on this date. Earlier messages
# describe preparation or the previous CTNH server and are outside the scope of
# the GTNH-server-issue classifier.
GTNH_OPEN_AT = "2026-09-06 00:00:00"

_STRUCTURED_MARKERS = re.compile(
    r"\[(?:text|reply|mixed|media_placeholder|image|video|file|audio|contact|"
    r"unknown|无内容)\]",
    re.IGNORECASE,
)
_MEDIA_FILENAME = re.compile(
    r"\b[0-9A-F]{8,}(?:\.(?:png|jpe?g|gif|webp|mp4))?\b",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")
_CTNH = re.compile(r"(?<![a-z])ctnh(?![a-z])", re.IGNORECASE)
_GTNH = re.compile(r"(?<![a-z])gtnh(?![a-z])", re.IGNORECASE)
_SERVICE_NOUN = (
    r"(?:服务器|服务端|客户端|整合包|模组|启动器|存档|任务书|游戏)"
)
_ISSUE_WORD = (
    r"(?:崩溃|崩了|卡死|卡顿|掉线|闪退|报错|进不去|进不了|连不上|"
    r"连接失败|延迟|重启|宕机|打不开|用不了)"
)
_SERVER_ISSUE_PHRASE = re.compile(
    rf"(?:{_SERVICE_NOUN}.{{0,6}}{_ISSUE_WORD}|"
    rf"{_ISSUE_WORD}.{{0,6}}{_SERVICE_NOUN})"
)


def _remove_duplicate_segments(text: str) -> str:
    """Remove the duplicated body appended by the QQ history exporter."""
    segments = [part.strip() for part in _STRUCTURED_MARKERS.split(text)]
    segments = [part for part in segments if part]
    if not segments:
        return ""
    if len(segments) > 1 and len(set(segments)) == 1:
        return segments[0]
    return max(segments, key=len)


def normalize_text(text: str | None) -> str:
    """Return compact message text without QQ exporter artifacts."""
    if not text:
        return ""
    cleaned = _remove_duplicate_segments(str(text))
    cleaned = _STRUCTURED_MARKERS.sub(" ", cleaned)
    cleaned = _MEDIA_FILENAME.sub(" ", cleaned)
    return _WHITESPACE.sub(" ", cleaned).strip()


def build_model_text(
    current_text: str,
    context_before: Sequence[str] | None = None,
    *,
    context_limit: int = 2,
    context_chars: int = 180,
) -> str:
    """Build a causal input from recent history and the current message."""
    current = normalize_text(current_text)
    previous: list[str] = []
    for item in list(context_before or [])[-context_limit:]:
        cleaned = normalize_text(item)
        if cleaned:
            previous.append(cleaned[:context_chars])
    context = " [上文] ".join(previous)
    if context and current:
        return f"[上文] {context} [当前] {current}"
    if context:
        return f"[上文] {context}"
    return current


def curate_record(record: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Filter out-of-scope messages and correct CTNH-only silver labels."""
    if str(record.get("time", "")) < GTNH_OPEN_AT:
        return None, "before_gtnh_open"

    curated = dict(record)
    current = normalize_text(str(record.get("text", "")))
    label = str(record.get("label", ""))

    # CTNH memories are not current GTNH server issues. If GTNH is explicitly
    # mentioned in the current message, keep the original label because it may
    # be a current GTNH/CTNH comparison.
    if label == GTNH_SERVER_ISSUE and _CTNH.search(current) and not _GTNH.search(current):
        curated["label"] = DAILY_CHAT
        return curated, "ctnh_only_relabelled_daily"

    return curated, "kept"


def rule_override(current_text: str) -> tuple[str, str] | None:
    """Apply high-confidence boundaries that the silver-label model may miss."""
    current = normalize_text(current_text)
    if _CTNH.search(current) and not _GTNH.search(current):
        return DAILY_CHAT, "explicit_ctnh_only"
    if _SERVER_ISSUE_PHRASE.search(current):
        return GTNH_SERVER_ISSUE, "explicit_server_failure"
    return None


def load_classifier(path: str | Path) -> dict[str, Any]:
    """Load a trained classifier payload created by the training script."""
    return joblib.load(Path(path))


def predict_text(
    payload: Mapping[str, Any],
    current_text: str,
    context_before: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Predict one message with its causal context."""
    pipeline = payload["pipeline"]
    threshold = float(payload["threshold"])
    include_context = bool(payload.get("config", {}).get("include_context", True))
    model_text = (
        build_model_text(current_text, context_before)
        if include_context
        else normalize_text(current_text)
    )
    probabilities = pipeline.predict_proba([model_text])[0]
    class_index = {
        label: index for index, label in enumerate(pipeline.classes_)
    }
    server_probability = float(probabilities[class_index[GTNH_SERVER_ISSUE]])
    daily_probability = float(probabilities[class_index[DAILY_CHAT]])
    model_label = (
        GTNH_SERVER_ISSUE if server_probability >= threshold else DAILY_CHAT
    )
    override = rule_override(current_text)
    label = override[0] if override else model_label
    return {
        "label": label,
        "is_gtnh_server_issue": label == GTNH_SERVER_ISSUE,
        "model_label": model_label,
        "decision_source": "rule_override" if override else "model",
        "rule_override": override[1] if override else None,
        "server_issue_probability": round(server_probability, 6),
        "daily_chat_probability": round(daily_probability, 6),
        "threshold": threshold,
        "model_text": model_text,
    }

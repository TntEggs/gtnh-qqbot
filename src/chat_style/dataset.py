"""Build a privacy-scrubbed QQ group style SFT dataset."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .prompts import SYSTEM_PROMPT, build_user_prompt

_BRACKET_PLACEHOLDER = re.compile(
    r"\[(?:图片|视频|文件|名片|转发消息|合并转发|引用|媒体占位|media_placeholder|"
    r"text|reply|mixed|image|video|file|audio|contact|unknown|无内容)\]",
    re.I,
)
_SERIALIZED_PLACEHOLDER = re.compile(r"\[[a-z_]{3,24}\]", re.I)
_MEDIA_SERIALIZED_PLACEHOLDER = re.compile(
    r"\[(?:media_placeholder|reply|mixed|image|video|file|audio|contact)\]",
    re.I,
)
_MEDIA_DETAIL = re.compile(
    r"(?:content_type|media_sub|video_flag)\s*=\s*[-\d]+",
    re.I,
)
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_MENTION = re.compile(r"@[^\s|，。！？:：]+")
_LONG_NUMBER = re.compile(r"(?<!\d)\d{6,12}(?!\d)")
_HEX_FILE = re.compile(r"\b[0-9A-F]{16,}(?:\.(?:png|jpe?g|gif|webp|mp4))?\b", re.I)
_SPACE = re.compile(r"[ \t\u3000]+")
_NEWLINES = re.compile(r"[\r\n]+")
_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)
_REPEATED = re.compile(r"(.)\1{7,}")

_TARGET_REJECT_MARKERS = {
    "[图片]",
    "[视频]",
    "[文件]",
    "[名片]",
    "[转发消息]",
    "[合并转发]",
    "[引用]",
    "[媒体占位]",
    "[media_placeholder]",
    "[unknown]",
    "<无内容>",
    "已撤回",
    "加入群",
    "群号",
}
_BOT_MARKERS = ("bot", "机器人", "宣发", "自动回复")
_MODEL_MEDIA_MARKERS = {
    "图片": "[图片]",
    "视频": "[视频]",
    "文件": "[文件]",
    "名片": "[名片]",
    "转发消息": "[转发]",
    "合并转发": "[转发]",
    "引用": "[引用]",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unwrap_duplicate_text(value: str) -> str:
    """Source rows often end in ``[text] original text``; keep it once."""

    match = re.match(r"^(.*?)\s+\[text\]\s+(.*)$", value, re.I | re.S)
    if match:
        first = match.group(1).strip()
        second = match.group(2).strip()
        if first and second and (first == second or first in second or second in first):
            return first if len(first) <= len(second) else second
    return value


def _collapse_repeated_normalized_text(text: str) -> str:
    """Collapse ``message`` plus a parser duplicate such as ``message message``."""

    compact = "".join(character for character in text.casefold() if character.isalnum())
    if len(compact) < 4 or len(compact) % 2:
        return text
    half = len(compact) // 2
    if compact[:half] != compact[half:]:
        return text

    seen = 0
    for index, character in enumerate(text):
        if character.isalnum():
            seen += 1
            if seen == half:
                return text[: index + 1].strip()
    return text


def clean_text(
    value: Any,
    *,
    preserve_media: bool = False,
    sensitive_terms: Iterable[str] = (),
) -> str:
    """Remove identifiers and QQ serialization noise."""

    text = _unwrap_duplicate_text(str(value or ""))
    for term in sorted(
        {str(item).strip() for item in sensitive_terms if len(str(item).strip()) >= 3},
        key=len,
        reverse=True,
    ):
        text = text.replace(term, "[群友]")
    media_markers: list[str] = []
    if preserve_media:
        for key, marker in _MODEL_MEDIA_MARKERS.items():
            if f"[{key}]" in text:
                media_markers.append(marker)

    text = _HEX_FILE.sub(" ", text)
    text = _MEDIA_DETAIL.sub(" ", text)
    text = _URL.sub("[链接]", text)
    text = _EMAIL.sub("[邮箱]", text)
    text = _MENTION.sub("[群友]", text)
    text = _LONG_NUMBER.sub("[数字]", text)
    text = _BRACKET_PLACEHOLDER.sub(" ", text)
    text = _SERIALIZED_PLACEHOLDER.sub(" ", text)
    text = text.replace("|", " ")
    text = _NEWLINES.sub(" ", text)
    text = _SPACE.sub(" ", text).strip(" \t|")
    text = _collapse_repeated_normalized_text(text)

    if preserve_media and media_markers:
        prefix = " ".join(dict.fromkeys(media_markers))
        text = f"{prefix} {text}".strip()
    return text


def target_is_usable(raw: Any, sender: Any = "") -> bool:
    """Whether a message is suitable as a style completion target."""

    raw_text = str(raw or "")
    sender_text = str(sender or "")
    if not raw_text or any(marker in raw_text for marker in _TARGET_REJECT_MARKERS):
        return False
    if _MEDIA_SERIALIZED_PLACEHOLDER.search(raw_text):
        return False
    if any(marker in sender_text.casefold() for marker in _BOT_MARKERS):
        return False
    if _URL.search(raw_text) or _EMAIL.search(raw_text):
        return False
    if re.search(r"(?<!\d)\d{6,12}(?!\d)", raw_text):
        return False
    if "@" in raw_text:
        return False
    cleaned = clean_text(raw_text)
    if not 1 <= len(cleaned) <= 96:
        return False
    if cleaned.lower() in {"[链接]", "[邮箱]", "[数字]", "[群友]"}:
        return False
    if _PUNCT_ONLY.fullmatch(cleaned) or _REPEATED.search(cleaned):
        return False
    return any(character.isalnum() for character in cleaned)


def normalize_for_dedup(value: str) -> str:
    return re.sub(r"[\W_]+", "", value.casefold(), flags=re.UNICODE)


def _alias_map(senders: Iterable[str]) -> dict[str, str]:
    aliases = {}
    for index, sender in enumerate(dict.fromkeys(senders)):
        aliases[sender] = f"群友{chr(ord('A') + index % 26)}"
    return aliases


@dataclass(frozen=True)
class BuildConfig:
    max_context_messages: int = 6
    max_context_item_chars: int = 120
    max_context_chars: int = 260
    max_target_chars: int = 96
    min_record_tokens_guess: int = 24


def _group_rows(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split = str(row.get("split") or "train")
        block_id = int(row.get("block_id") or 0)
        grouped[(split, block_id)].append(row)
    return grouped


def build_records(
    rows: Iterable[dict[str, Any]],
    *,
    config: BuildConfig | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Create split-safe instruction records from chronological chat rows."""

    config = config or BuildConfig()
    grouped = _group_rows(rows)
    all_rows = [row for block_rows in grouped.values() for row in block_rows]
    sensitive_terms = {
        str(row.get("sender") or "").strip() for row in all_rows
    }
    records: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    seen_targets: set[str] = set()
    rejected = Counter()
    source_counts = Counter()
    label_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
        "test": Counter(),
    }

    split_order = {"train": 0, "validation": 1, "test": 2}
    ordered_groups = sorted(
        grouped.items(),
        key=lambda item: (
            split_order.get(item[0][0], 9),
            min(int(row.get("timestamp") or 0) for row in item[1]),
            item[0][1],
        ),
    )
    for (split, block_id), block_rows in ordered_groups:
        if split not in records:
            split = "train"
        block_rows.sort(key=lambda item: (int(item.get("timestamp") or 0), str(item.get("id") or "")))
        source_counts[split] += len(block_rows)
        aliases = _alias_map(str(row.get("sender") or "") for row in block_rows)
        context_buffer: list[str] = []

        for row in block_rows:
            raw = row.get("text", "")
            sender = str(row.get("sender") or "")
            prior_context = list(context_buffer)
            context_text = clean_text(
                raw,
                preserve_media=True,
                sensitive_terms=sensitive_terms,
            )
            if len(context_text) > config.max_context_item_chars:
                context_text = context_text[: config.max_context_item_chars].rstrip() + "…"
            if context_text:
                context_buffer.append(f"{aliases.get(sender, '群友A')}：{context_text}")
                if len(context_buffer) > config.max_context_messages:
                    context_buffer = context_buffer[-config.max_context_messages :]
                while sum(len(line) for line in context_buffer) > config.max_context_chars and len(context_buffer) > 1:
                    context_buffer.pop(0)

            if not target_is_usable(raw, sender):
                rejected["target_filter"] += 1
                continue
            target = clean_text(raw, sensitive_terms=sensitive_terms)
            if len(target) > config.max_target_chars:
                rejected["target_too_long"] += 1
                continue
            if not prior_context:
                rejected["no_context"] += 1
                continue

            target_key = normalize_for_dedup(target)
            if len(target_key) < 2 or target_key in seen_targets:
                rejected["duplicate_target"] += 1
                continue

            prompt_context = "\n".join(prior_context)
            user_prompt = build_user_prompt(prompt_context)
            record_seed = f"{split}\0{block_id}\0{row.get('id')}\0{target_key}"
            record_id = hashlib.sha256(record_seed.encode("utf-8")).hexdigest()[:20]
            label = str(row.get("label") or "unknown")
            record = {
                "id": record_id,
                "task": "qq_group_style_continuation",
                "split": split,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": target},
                ],
                "metadata": {
                    "source_type": "qq_group_chat",
                    "source_block": block_id,
                    "label": label,
                    "target_chars": len(target),
                    "context_messages": len(prior_context),
                },
            }
            records[split].append(record)
            seen_targets.add(target_key)
            label_counts[split][label] += 1
            rejected["accepted"] += 1

    stats = _summarize(records, source_counts, label_counts, rejected)
    return records, stats


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _summarize(
    records: dict[str, list[dict[str, Any]]],
    source_counts: Counter[str],
    label_counts: dict[str, Counter[str]],
    rejected: Counter[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "source_messages": dict(source_counts),
        "records": {split: len(items) for split, items in records.items()},
        "labels": {split: dict(counts) for split, counts in label_counts.items()},
        "rejected": dict(rejected),
    }
    for split, items in records.items():
        chars = [int(item["metadata"]["target_chars"]) for item in items]
        context_sizes = [int(item["metadata"]["context_messages"]) for item in items]
        summary[f"{split}_target_chars"] = {
            "min": min(chars) if chars else 0,
            "p50": _percentile(chars, 0.50),
            "p90": _percentile(chars, 0.90),
            "max": max(chars) if chars else 0,
            "mean": round(sum(chars) / len(chars), 2) if chars else 0,
        }
        summary[f"{split}_context_messages"] = {
            "mean": round(sum(context_sizes) / len(context_sizes), 2) if context_sizes else 0,
            "max": max(context_sizes) if context_sizes else 0,
        }
    return summary


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

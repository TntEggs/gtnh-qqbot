"""Consistent AI notice and reference footer for factual answers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

AI_NOTICE = (
    "AI 提醒：以上内容由 AI 根据本地资料整理，可能与当前整合包版本、"
    "服务器配置或实际基地状态存在差异；关键机制请结合任务书，配方与数值"
    "请以 NEI、全息投影和机器控制器为准。"
)
_AI_NOTICE_MARKER = "AI 提醒："
PLAYER_FEEDBACK_PROMPT = (
    "玩家反馈（1–5）：\n"
    "1 很差 | 2 较差 | 3 一般 | 4 满意 | 5 很好\n"
    "回复格式：/feedback 4 [可选原因]"
)
_PLAYER_FEEDBACK_MARKER = "玩家反馈（1–5）："


def _display_reference(value: str) -> str:
    item = str(value or "").strip()
    if not item:
        return ""
    if item.startswith(("http://", "https://")):
        return item
    normalized = item.replace("\\", "/")
    marker = "knowledge/"
    if marker in normalized:
        return normalized[normalized.index(marker) :]
    if normalized.startswith("/"):
        return Path(normalized).name
    return item


def append_ai_notice_and_references(
    answer: str,
    sources: Iterable[str] = (),
    *,
    include_references: bool = True,
    include_feedback: bool = True,
) -> str:
    value = str(answer or "").strip()
    if _AI_NOTICE_MARKER in value:
        return (
            append_player_feedback(value)
            if include_feedback
            else value
        )
    references: list[str] = []
    for source in sources:
        display = _display_reference(str(source))
        if display and display not in references:
            references.append(display)
        if len(references) >= 4:
            break
    sections = [value, AI_NOTICE]
    if include_references:
        lines = ["参考资料："]
        lines.extend(f"- {item}" for item in references)
        if not references:
            lines.append("- 暂无可靠参考资料")
        sections.append("\n".join(lines))
    formatted = "\n\n".join(section for section in sections if section)
    return append_player_feedback(formatted) if include_feedback else formatted


def append_data_sources(
    answer: str,
    sources: Iterable[str] = (),
) -> str:
    """Append only the factual source list used by the single-model runtime."""
    value = str(answer or "").strip()
    references: list[str] = []
    for source in sources:
        display = _display_reference(str(source))
        if display and display not in references:
            references.append(display)
        if len(references) >= 4:
            break
    lines = ["数据来源："]
    lines.extend(f"- {item}" for item in references)
    if not references:
        lines.append("- 暂无可靠数据来源")
    return "\n\n".join([value, "\n".join(lines)])


def append_player_feedback(answer: str) -> str:
    value = str(answer or "").strip()
    if _PLAYER_FEEDBACK_MARKER in value:
        return value
    return "\n\n".join(
        section
        for section in (value, PLAYER_FEEDBACK_PROMPT)
        if section
    )


def strip_player_feedback(answer: str) -> str:
    value = str(answer or "").strip()
    marker = f"\n\n{_PLAYER_FEEDBACK_MARKER}"
    if marker in value:
        return value.split(marker, maxsplit=1)[0].strip()
    return value


def strip_ai_footer(answer: str) -> str:
    value = str(answer or "").strip()
    marker = f"\n\n{_AI_NOTICE_MARKER}"
    if marker in value:
        return value.split(marker, maxsplit=1)[0].strip()
    return re.sub(
        rf"\n\n{re.escape(_AI_NOTICE_MARKER)}.*$",
        "",
        value,
        flags=re.S,
    ).strip()

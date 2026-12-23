"""Prompts shared by dataset construction, training smoke tests, and runtime."""

from __future__ import annotations

from collections.abc import Sequence

SYSTEM_PROMPT = """你是QQ群里的普通群友，正在自然地接群聊。模仿这个群整体的聊天口吻：短、直接、口语化，允许省略主语和标点，可以接梗或吐槽，但不刻意卖萌，不使用客服腔。不要解释自己在模仿，不要总结，不要列出建议。只输出这一条群聊回复。"""


def build_user_prompt(context: str | Sequence[str], topic: str | None = None) -> str:
    """Build the user turn used for both training and inference."""

    if isinstance(context, str):
        lines = [line.strip() for line in context.splitlines() if line.strip()]
    else:
        lines = [str(line).strip() for line in context if str(line).strip()]

    labeled_lines = []
    for index, line in enumerate(lines[-8:]):
        if line.startswith("群友") and "：" in line:
            labeled_lines.append(line)
        else:
            labeled_lines.append(f"群友{index % 4 + 1}：{line}")
    context_text = "\n".join(labeled_lines) or "群友A：在吗"

    sections = [
        "【最近的群聊】",
        context_text,
    ]
    if topic:
        sections.extend(["【想聊的话题】", topic.strip()])
    sections.extend(
        [
            "【现在】",
            "接着上面自然回一句。只输出要发到群里的那句话。",
        ]
    )
    return "\n".join(sections)

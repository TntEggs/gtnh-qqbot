from __future__ import annotations

import pytest

from src.base_advisor.prompts import (
    CONVERSATION_INTENT_SYSTEM_PROMPT,
    build_intent_system_prompt,
)


def test_intent_prompt_defines_four_categories_and_evidence_boundaries() -> None:
    prompt = CONVERSATION_INTENT_SYSTEM_PROMPT

    for label in (
        "inventory_query",
        "base_advice",
        "knowledge_fact",
        "casual_chat",
        "mixed",
    ):
        assert label in prompt
    assert "证据来源" in prompt
    assert "不要输出分类" in prompt
    assert "不要只看当前一句" in prompt
    assert "最终回答都使用简体中文" in prompt


def test_intent_prompt_marks_the_current_route_as_authoritative() -> None:
    prompt = build_intent_system_prompt(
        "只回答最终结果。",
        intent_family="knowledge_fact",
    )

    assert prompt.startswith(CONVERSATION_INTENT_SYSTEM_PROMPT)
    assert "当前对话类型：knowledge_fact" in prompt
    assert "以当前对话类型为准" in prompt
    assert "【回答职责】\n只回答最终结果。" in prompt
    assert prompt.endswith(
        "6. “AI 提醒”和“参考资料”由运行时统一追加；"
        "不要自行编造引用、链接或页脚。"
    )
    assert "内部匹配置信度应至少达到 0.80" in prompt


def test_intent_prompt_rejects_unknown_route_labels() -> None:
    with pytest.raises(ValueError, match="不支持的对话类型"):
        build_intent_system_prompt("回答。", intent_family="other")

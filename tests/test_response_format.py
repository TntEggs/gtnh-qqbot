from __future__ import annotations

from pathlib import Path

from scripts.qqbot_simulator import format_reply
from src.base_advisor.response_format import (
    PLAYER_FEEDBACK_PROMPT,
    append_ai_notice_and_references,
    append_player_feedback,
    strip_player_feedback,
)
from src.base_advisor.runtime import BaseSituationAdvisor

ROOT = Path(__file__).resolve().parents[1]


def test_ai_notice_and_references_are_separated_and_deduplicated() -> None:
    formatted = append_ai_notice_and_references(
        "正文第一段。\n\n正文第二段。",
        [
            "https://example.com/wiki",
            "C:/workspace/knowledge/gtnh_quick_facts.json",
            "knowledge/gtnh_quick_facts.json",
            "第二章",
            "第三章",
            "第四章",
        ],
    )

    assert "\n\nAI 提醒：" in formatted
    assert "\n\n参考资料：\n- https://example.com/wiki" in formatted
    assert formatted.count("knowledge/gtnh_quick_facts.json") == 1
    assert formatted.endswith(PLAYER_FEEDBACK_PROMPT)
    assert formatted.index("AI 提醒：") < formatted.index("参考资料：")
    assert formatted.index("参考资料：") < formatted.index("玩家反馈")
    assert len(formatted.splitlines()) < 20
    assert append_player_feedback(formatted) == formatted
    assert "玩家反馈" not in strip_player_feedback(formatted)


def test_knowledge_answer_gets_footer_once_through_bat_formatter() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    result = advisor.diagnose(text="净化水线")
    answer = result["diagnosis"]["answer"]

    assert answer.count("AI 提醒：") == 1
    assert "参考资料：" in answer
    assert "knowledge/gtnh_quick_facts.json" in answer
    assert answer.endswith(PLAYER_FEEDBACK_PROMPT)
    reply = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    )
    assert reply.count("AI 提醒：") == 1
    assert reply.count("玩家反馈（1–5）：") == 1
    assert reply.endswith(PLAYER_FEEDBACK_PROMPT)

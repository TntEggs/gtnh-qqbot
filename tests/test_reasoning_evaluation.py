from __future__ import annotations

from scripts.evaluate_evidence_reasoning import answer_match, grounded_fields


def test_grounded_evaluation_extracts_evidence_and_question() -> None:
    fields = grounded_fields(
        {
            "messages": [
                {"role": "system", "content": "证据不是照抄答案"},
                {
                    "role": "user",
                    "content": (
                        "已核对证据：\n先查供电，再超频。\n\n"
                        "问题：EBF 太慢怎么办？"
                    ),
                },
                {
                    "role": "assistant",
                    "content": "结论：先查供电。依据：供电限制。下一步：超频。",
                },
            ]
        }
    )

    assert fields == (
        "EBF 太慢怎么办？",
        "先查供电，再超频。",
        "结论：先查供电。依据：供电限制。下一步：超频。",
    )


def test_answer_match_uses_content_terms() -> None:
    expected = "结论：先查供电。依据：供电不足会停机。下一步：再超频。"
    strong = "结论：先查供电。依据：供电不足会停机。下一步：再超频。"
    weak = "结论：换线圈。"

    assert answer_match(strong, expected) == 1.0
    assert answer_match(weak, expected) < 0.5


def test_answer_match_ignores_generic_boilerplate() -> None:
    expected = (
        "在HV阶段，真空冷冻机冷却热锭。\n"
        "排查时先查供电和热材料输入。\n"
        "精确配方、数量或概率应以 GTNH 2.9.0 对应 NEI 和页面为准。\n"
        "场景：GTNH 2.9.0；模拟玩家；HV"
    )
    answer = (
        "结论：HV阶段先查供电和热材料输入。"
        "依据：真空冷冻机需要持续冷却热锭。"
    )

    assert answer_match(answer, expected) >= 0.8

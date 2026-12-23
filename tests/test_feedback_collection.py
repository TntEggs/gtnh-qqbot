from __future__ import annotations

import json

from scripts.qqbot_simulator import (
    append_feedback_jsonl,
    format_reply,
    parse_feedback_command,
)
from scripts.export_player_feedback import negative_candidate, sft_record


def test_feedback_command_accepts_five_levels_and_comment() -> None:
    assert parse_feedback_command("/feedback 1") == (1, "")
    assert parse_feedback_command("/feedback 5 很有帮助") == (5, "很有帮助")
    assert parse_feedback_command("/评分 3") == (3, "")
    assert parse_feedback_command("/反馈 4 条件说清楚了") == (
        4,
        "条件说清楚了",
    )
    assert parse_feedback_command("/feedback 6") is None
    assert parse_feedback_command("5") is None


def test_feedback_jsonl_is_append_only_and_utf8(tmp_path) -> None:
    path = tmp_path / "feedback.jsonl"
    append_feedback_jsonl(
        path,
        {
            "schema": "gtnh_player_feedback.v1",
            "score": 5,
            "comment": "回答直接",
        },
    )
    append_feedback_jsonl(
        path,
        {
            "schema": "gtnh_player_feedback.v1",
            "score": 2,
            "comment": "缺少条件",
        },
    )

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["score"] for row in rows] == [5, 2]
    assert rows[0]["comment"] == "回答直接"


def test_casual_reply_also_gets_feedback_prompt() -> None:
    reply = format_reply(
        mode="private",
        result={
            "mode": "casual",
            "diagnosis": {"answer": "那就先休息一下。"},
        },
        image_path=None,
        requirements=[],
    )

    assert reply.startswith("那就先休息一下。")
    assert reply.endswith("/feedback 4 [可选原因]")
    assert "1 很差 | 2 较差 | 3 一般 | 4 满意 | 5 很好" in reply


def test_accepted_feedback_converts_to_sft_messages() -> None:
    record = sft_record(
        {
            "created_at": "2026-12-04T00:00:00+00:00",
            "score": 5,
            "comment": "条件完整",
            "question": "EBF 炉温够了为什么还慢",
            "answer": "结论：先查供电。依据：炉温门槛已满足。下一步：再看超频。",
        }
    )

    assert record["kind"] == "player_feedback_accepted"
    assert record["feedback_score"] == 5
    assert [item["role"] for item in record["messages"]] == [
        "system",
        "user",
        "assistant",
    ]


def test_low_score_feedback_converts_to_negative_candidate() -> None:
    record = negative_candidate(
        {
            "created_at": "2026-12-04T00:00:00+00:00",
            "score": 2,
            "comment": "把炉温前提答反了",
            "question": "EBF 炉温已经够了，为什么还慢",
            "answer": "因为线圈温度不够，所以继续换线圈。",
            "route": {"task_type": "process"},
            "sources": ["knowledge/gtnh_quick_facts.json"],
        }
    )

    assert record["training_role"] == "negative"
    assert record["pair_status"] == "needs_chosen_correction"
    assert record["feedback_score"] == 2
    assert "继续换线圈" in record["rejected"]
    assert record["rejection_reason"] == "把炉温前提答反了"

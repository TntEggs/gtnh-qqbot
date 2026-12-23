from src.perception.chat_classifier import (
    DAILY_CHAT,
    GTNH_SERVER_ISSUE,
    build_model_text,
    curate_record,
    normalize_text,
    rule_override,
)


def record(
    text: str,
    label: str = GTNH_SERVER_ISSUE,
    time: str = "2026-09-10 12:00:00",
) -> dict:
    return {
        "time": time,
        "text": text,
        "context_before": [],
        "label": label,
        "confidence": "high",
    }


def test_normalize_removes_exporter_duplicate() -> None:
    assert normalize_text("高炉又停电了 [text] 高炉又停电了") == "高炉又停电了"


def test_normalize_removes_media_artifacts() -> None:
    assert normalize_text("[image] A1B2C3D4E5F6.png") == ""
    assert normalize_text("[reply] 可以 [reply] 可以") == "可以"


def test_build_model_text_uses_only_causal_context() -> None:
    text = build_model_text("怎么修？", ["服务器又卡了", "[image] A1B2C3D4"])
    assert text == "[上文] 服务器又卡了 [当前] 怎么修？"


def test_pre_open_records_are_excluded() -> None:
    curated, reason = curate_record(
        record("CTNH的产线怎么搭", time="2026-09-05 23:59:59")
    )
    assert curated is None
    assert reason == "before_gtnh_open"


def test_ctnh_only_issue_is_relabelled_daily() -> None:
    curated, reason = curate_record(record("CTNH的三峡大坝有bug"))
    assert curated is not None
    assert curated["label"] == DAILY_CHAT
    assert reason == "ctnh_only_relabelled_daily"


def test_gtnh_ctnh_comparison_keeps_server_label() -> None:
    curated, reason = curate_record(record("GTNH的爆炸威力比CTNH大很多"))
    assert curated is not None
    assert curated["label"] == GTNH_SERVER_ISSUE
    assert reason == "kept"


def test_explicit_failures_are_rule_overrides() -> None:
    assert rule_override("服务器又崩了，进不去") == (
        GTNH_SERVER_ISSUE,
        "explicit_server_failure",
    )
    assert rule_override("以前CTNH的三峡大坝真有意思") == (
        DAILY_CHAT,
        "explicit_ctnh_only",
    )
    assert rule_override("今天晚饭吃什么") is None

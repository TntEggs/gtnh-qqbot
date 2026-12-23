import json
import csv

from scripts.build_qq_qa_dataset import (
    Message,
    answer_score,
    answer_matches_question_intent,
    build_dataset,
    extract_message_text,
    find_qa_pairs,
    normalize_text,
    question_score,
    write_raw_chat_csv,
)


def _message(text: str, sender: str, index: int, minute: int = 0) -> Message:
    from datetime import datetime, timedelta

    return Message(
        text=text,
        sender_key=sender,
        timestamp=datetime(2026, 1, 1, 12, 0) + timedelta(minutes=minute),
        index=index,
        has_quote=False,
    )


def test_extract_message_text_uses_text_segments_and_tracks_quote() -> None:
    text, has_quote = extract_message_text(
        [
            ["[被引用的消息][文本]", "高炉怎么搭"],
            ["[文本]", "先放主机再放仓室"],
            ["[图片]", "ignored.png"],
        ]
    )
    assert "高炉怎么搭" not in text
    assert "先放主机再放仓室" in text
    assert has_quote


def test_normalize_redacts_common_private_identifiers() -> None:
    text = normalize_text("联系 13812345678 或 a@b.com https://example.com/x")
    assert "13812345678" not in text
    assert "a@b.com" not in text
    assert "https://example.com" not in text


def test_question_score_prefers_domain_question_over_noise() -> None:
    assert question_score("高炉结构怎么搭？") > 0.7
    assert question_score("哈哈哈哈") == 0
    assert question_score("那这个呢") < 0.5
    assert question_score("EV 用不了多少铂") < 0.5


def test_find_qa_pairs_links_different_speaker_within_window() -> None:
    messages = [
        _message("高炉多方块结构需要几个仓室？", "asker", 0, 0),
        _message("这机器我也不清楚", "other", 1, 1),
        _message(
            "高炉需要主机和输入输出仓室，先用 LV 能源仓测试结构是否成型。",
            "answerer",
            2,
            2,
        ),
    ]
    for message in messages:
        message.is_question = question_score(message.text) >= 0.5
    pairs = find_qa_pairs(messages)
    assert pairs
    assert pairs[0]["answer_messages"][0].sender_key == "answerer"


def test_answer_score_rejects_media_only_and_generic_reply() -> None:
    assert answer_score("AE 怎么做？", "[图片]", latency_seconds=10)["total"] == 0
    assert answer_score("AE 怎么做？", "可以", latency_seconds=10)["total"] == 0
    strong = answer_score(
        "AE 存储网络怎么做？",
        "先做 AE 的 ME 控制器和存储元件，再接终端验证网络供电。",
        latency_seconds=20,
    )
    assert strong["total"] > 0.5
    assert strong["shared_terms"] >= 1


def test_answer_intent_filter_rejects_mismatched_answer_types() -> None:
    assert not answer_matches_question_intent(
        "兰波顿为什么会炸？",
        "配合兰波顿可以限制输出",
    )
    assert not answer_matches_question_intent(
        "大硅岩需要几台？",
        "超能硅岩板可以合成",
    )
    assert answer_matches_question_intent(
        "大硅岩需要几台？",
        "至少需要两台大硅岩，后续再扩到四台。",
    )


def test_build_dataset_writes_anonymized_split_and_manifest(tmp_path) -> None:
    source = tmp_path / "group.json"
    source.write_text(
        json.dumps(
            [
                {
                    "time": "2026-01-01 12:00:00",
                    "sender": "real-name",
                    "sender_qq": 123456,
                    "contents": [["[文本]", "AE 存储网络怎么做？"]],
                },
                {
                    "time": "2026-01-01 12:01:00",
                    "sender": "answer-name",
                    "sender_qq": 654321,
                    "contents": [
                        [
                            "[文本]",
                            "先做 ME 控制器、存储元件和终端，确认 AE 网络供电稳定。",
                        ]
                    ],
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    manifest = build_dataset([source], output, min_score=0.6)
    assert manifest["counts"]["high_quality"] == 1
    row = json.loads((output / "high_quality.jsonl").read_text(encoding="utf-8"))
    assert row["group_ref"] == "group_01"
    assert row["asker_ref"] != "123456"
    assert "real-name" not in json.dumps(row, ensure_ascii=False)
    assert (output / "review_candidates.jsonl").read_text(encoding="utf-8")
    assert (output / "sft_messages.jsonl").read_text(encoding="utf-8")
    with (output / "high_quality.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        csv_rows = list(csv.DictReader(handle))
    assert csv_rows[0]["question"] == normalize_text("AE 存储网络怎么做？")
    assert (output / "review_candidates.csv").is_file()
    assert (output / "sft_messages.csv").is_file()
    assert (output / "manifest.json").is_file()


def test_write_raw_chat_csv_flattens_contents(tmp_path) -> None:
    source = tmp_path / "group.json"
    source.write_text(
        json.dumps(
            [
                {
                    "time": "2026-01-01 12:00:00",
                    "sender": "tester",
                    "sender_qq": 123456,
                    "contents": [["[文本]", "高炉怎么搭"], ["[图片]", "x.png"]],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    written = write_raw_chat_csv([source], tmp_path / "csv")
    with written[0].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["sender_qq"] == "123456"
    assert "[文本]: 高炉怎么搭" in rows[0]["contents"]

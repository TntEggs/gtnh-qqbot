from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts import build_unified_gtnh_dataset as unified

ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_unified_dataset_covers_every_page_and_keeps_entity_split(tmp_path, monkeypatch) -> None:
    zh = tmp_path / "zh.jsonl"
    en = tmp_path / "en.jsonl"
    aliases = tmp_path / "aliases.jsonl"
    output = tmp_path / "dataset"
    _write_jsonl(
        zh,
        [
            {
                "pageid": 1,
                "title": "测试机器",
                "url": "https://example.test/zh/1",
                "text": (
                    "章节-简介=测试机器是一种用于测试的 GTNH 多方块结构，"
                    "它会处理输入并输出测试产物。\n"
                    "章节-用途=用于验证统一数据集构建流程和证据覆盖。\n"
                    "章节-获取=通过装配线制作控制器。"
                ),
            }
        ],
    )
    _write_jsonl(
        en,
        [
            {
                "pageid": 2,
                "title": "Test Machine",
                "url": "https://example.test/en/2",
                "text": (
                    "The Test Machine is a multiblock used for automated testing. "
                    "It consumes power and produces deterministic test output. "
                    "The controller is assembled from casings and a maintenance hatch."
                ),
            }
        ],
    )
    _write_jsonl(
        aliases,
        [
            {
                "alias": "测试姬",
                "target_base_title": "测试机器",
            }
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_unified_gtnh_dataset.py",
            "--zh-snapshot",
            str(zh),
            "--en-snapshot",
            str(en),
            "--aliases",
            str(aliases),
            "--output",
            str(output),
        ],
    )

    unified.main()

    manifest = json.loads(
        (output / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    train = [
        json.loads(line)
        for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    validation = [
        json.loads(line)
        for line in (output / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows = train + validation

    assert manifest["pages_total"] == 2
    assert manifest["pages_used"] == 2
    assert manifest["examples"]["train"] + manifest["examples"]["validation"] == 4
    assert {row["kind"] for row in rows} == {
        "wiki_page_direct_recall",
        "wiki_page_with_evidence",
    }
    assert any("测试姬" in row["messages"][1]["content"] for row in train)
    assert all(row["messages"][2]["content"] for row in rows)


def test_page_split_is_stable() -> None:
    page = {"title": "Electric Blast Furnace"}
    assert unified.split_for_page(page) == unified.split_for_page(page)
    assert unified.split_for_page(page) in {"train", "validation"}


def test_required_community_aliases_are_present() -> None:
    rows = [
        json.loads(line)
        for line in (
            ROOT / "knowledge" / "gtnh_common_aliases.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    aliases = {row["alias"]: row["target_title"] for row in rows}

    assert aliases["大冰箱"] == "真空冷冻机"
    assert aliases["部装"] == "部件装配线"
    assert aliases["EBF"] == "工业高炉"
    assert aliases["DTPF"] == "超维度等离子锻炉"

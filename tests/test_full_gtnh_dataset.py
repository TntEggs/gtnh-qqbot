from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts import build_full_gtnh_dataset as full


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_bank(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "题号",
        "分类",
        "测试意图",
        "适用上下文",
        "测试问题",
        "参考答案与判定要点",
    )
    rows = []
    for index in range(1, 6):
        rows.append(
            {
                "题号": str(index),
                "分类": "知识",
                "测试意图": "事实",
                "适用上下文": "GTNH 2.9",
                "测试问题": f"测试问题 {index}",
                "参考答案与判定要点": f"测试答案 {index}",
            }
        )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path: Path) -> dict[str, Path]:
    zh = tmp_path / "zh.jsonl"
    en = tmp_path / "en.jsonl"
    aliases = tmp_path / "aliases.jsonl"
    common_aliases = tmp_path / "common_aliases.jsonl"
    entities = tmp_path / "entities.jsonl"
    multiblocks = tmp_path / "multiblocks.jsonl"
    quick_facts = tmp_path / "quick_facts.json"
    calculators = tmp_path / "calculators.json"
    markdown = tmp_path / "guide.md"
    qq = tmp_path / "qq.jsonl"
    bank = tmp_path / "bank.csv"
    quest_root = (
        tmp_path
        / "game"
        / "config"
        / "betterquesting"
        / "DefaultQuests"
        / "Quests"
    )

    _write_jsonl(
        zh,
        [
            {
                "pageid": 1,
                "title": "测试高炉",
                "url": "https://example.test/zh/1",
                "text": (
                    "章节-简介=测试高炉是用于验证数据集链接的多方块机器。\n"
                    "章节-用途=它会消耗电力并处理测试材料。\n"
                    "章节-获取=控制器由测试外壳和能源仓组成。"
                ),
                "updated": "2026-12-04T00:00:00Z",
            }
        ],
    )
    _write_jsonl(
        en,
        [
            {
                "pageid": 2,
                "title": "Test Furnace",
                "url": "https://example.test/en/2",
                "text": (
                    "The Test Furnace is a GTNH multiblock for deterministic "
                    "test processing. It consumes power and produces output."
                ),
                "updated": "2026-12-04T00:00:00Z",
            }
        ],
    )
    _write_jsonl(
        aliases,
        [{"alias": "测试姬", "target_base_title": "测试高炉"}],
    )
    _write_jsonl(common_aliases, [])
    _write_jsonl(
        entities,
        [
            {
                "entity_id": "entity-1",
                "title": "测试高炉",
                "kind": "multiblock",
                "aliases": ["测试姬"],
                "fields": {
                    "章节-简介": "用于测试的结构。",
                    "章节-用途": "处理测试材料。",
                },
                "url": "https://example.test/zh/1",
            }
        ],
    )
    _write_jsonl(
        multiblocks,
        [
            {
                "entity_id": "multi-1",
                "title": "测试高炉",
                "aliases": ["测试姬"],
                "url": "https://example.test/zh/1",
                "components": [
                    {
                        "name": "测试外壳",
                        "minimum": 10,
                        "maximum": 10,
                    }
                ],
            }
        ],
    )
    _write_json(
        quick_facts,
        {
            "facts": [
                {
                    "id": "test_fact",
                    "names": ["测试高炉"],
                    "answer": "测试事实必须保留来源。",
                    "source": "https://example.test/zh/1",
                }
            ]
        },
    )
    _write_json(
        calculators,
        {
            "version": "2.9",
            "calculators": [
                {
                    "id": "test_calculator",
                    "name": "测试计算器",
                    "url": "https://example.test/calculator",
                    "use_when": "计算测试吞吐。",
                    "inputs": ["机器等级", "配方耗时"],
                    "caveat": "参数不完整时不要猜。",
                    "source": "测试来源",
                }
            ],
        },
    )
    markdown.write_text(
        "# 测试指南\n\n## 自动化\n\n- 先保证输出不堵塞。\n- 再增加并行。\n",
        encoding="utf-8",
    )
    _write_jsonl(
        qq,
        [
            {
                "id": f"qq-{index}",
                "kind": "fact",
                "question": f"群聊问题 {index}",
                "answer": f"群聊答案 {index}",
            }
            for index in range(5)
        ],
    )
    _write_bank(bank)
    quest = quest_root / "TestLine" / "TestQuest.json"
    _write_json(
        quest,
        {
            "questIDHigh:4": 0,
            "questIDLow:4": 123,
            "properties:10": {
                "betterquesting:10": {
                    "name:8": "测试任务",
                    "desc:8": "这是一个用于验证任务书数据接入的测试任务。",
                    "isMain:1": 1,
                }
            },
        },
    )

    return {
        "zh_snapshot": zh,
        "en_snapshot": en,
        "aliases": aliases,
        "common_aliases": common_aliases,
        "entities": entities,
        "multiblocks": multiblocks,
        "quick_facts": quick_facts,
        "calculators": calculators,
        "markdown_file": markdown,
        "qq_qa": qq,
        "question_bank": bank,
        "game_dir": tmp_path / "game",
        "output": tmp_path / "output",
    }


def test_build_dataset_merges_sources_and_keeps_80_20(tmp_path) -> None:
    fixture = _fixture(tmp_path)
    markdown_file = fixture.pop("markdown_file")
    manifest = full.build_dataset(
        **fixture,
        markdown_paths=[markdown_file],
    )

    output = fixture["output"]
    train = full.read_jsonl(output / "train.jsonl")
    validation = full.read_jsonl(output / "validation.jsonl")
    test = full.read_jsonl(output / "test.jsonl")

    assert manifest["pages_total"] == 2
    assert manifest["source_records"]["wiki"] == 4
    assert manifest["source_records"]["entities"] >= 1
    assert manifest["source_records"]["multiblocks"] >= 1
    assert manifest["source_records"]["calculators"] >= 1
    assert manifest["source_records"]["quests"] >= 1
    assert manifest["source_records"]["markdown"] >= 1
    assert manifest["source_records"]["qq_chat"] == 5
    assert manifest["source_records"]["question_bank"] == 5
    assert test == []
    assert train and validation
    assert {row["id"] for row in train}.isdisjoint(
        {row["id"] for row in validation}
    )
    assert 0.12 <= len(validation) / (len(train) + len(validation)) <= 0.35
    assert manifest["access_policy"]["cloudflare_bypass"] is False


def test_deduplicate_examples_removes_identical_training_pairs() -> None:
    record = full.make_qa_record(
        record_id="a",
        source_type="test",
        question="同一个问题",
        answer="同一个答案",
        sources=["fixture"],
        split_group="a",
    )
    duplicate = {**record, "id": "b"}

    rows = full.deduplicate_examples([record, duplicate])

    assert len(rows) == 1


def test_parse_quest_uses_clean_description() -> None:
    path = Path("TestQuest.json")
    quest = full.parse_quest_record(
        path,
        {
            "properties:10": {
                "betterquesting:10": {
                    "name:8": "§a测试任务",
                    "desc:8": "第一行\\n第二行",
                }
            }
        },
    )

    assert quest is not None
    assert "§a" not in quest["title"]
    assert "第一行" in quest["description"]

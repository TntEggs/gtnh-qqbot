from __future__ import annotations

import json
from pathlib import Path

from scripts.extract_wiki_catalog import _parse_quantity, build_catalog


def _snapshot(path: Path, language: str) -> Path:
    pages = [
        {
            "pageid": 1,
            "title": "测试多方块",
            "url": "https://wiki.example/wiki/Test",
            "updated": "2026-12-01T00:00:00Z",
            "wikitext": (
                "{{条目/多方块结构\n"
                "|索引-内容版本=2.9.0\n"
                "|信息-尺寸=3×3×3\n"
                "|结构-主机位置=正面中央\n"
                "|信息-结构数据-1={{Item|测试机械方块}},6,任意位置\n"
                "|信息-结构数据-2={{Item|能源仓}},1+\n"
                "|信息-结构数据-3={{Item|输出总线}},0+\n"
                "|属性-英文名=Test Multiblock\n"
                "|属性-英文缩写=TM\n"
                "|属性-俗称=测试机、小方块\n"
                "|属性-等级=EV\n"
                "}}"
            ),
        },
        {
            "pageid": 2,
            "title": "旧名称",
            "url": "https://wiki.example/wiki/Old",
            "updated": "2026-12-01T00:00:00Z",
            "wikitext": "#REDIRECT [[测试多方块]]",
        },
    ]
    from scripts.extract_wiki_catalog import _write_jsonl

    _write_jsonl(path, pages)
    return path


def test_chinese_multiblock_blocks_aliases_and_redirects(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "wiki_zh_snapshot.jsonl", "zh")
    entities, aliases, summary = build_catalog([snapshot])

    assert summary["structured_entities"] == 1
    assert summary["multiblocks"] == 1
    assert summary["block_component_records"] == 3
    record = entities[0].summary()
    assert record["minimum_total_blocks"] == 7
    assert record["maximum_finite_total_blocks"] is None
    assert record["components"][0]["name"] == "测试机械方块"
    assert record["components"][1]["unbounded"] is True
    assert "Test Multiblock" in record["aliases"]
    assert "小方块" in record["aliases"]
    redirect = [row for row in aliases if row["alias_type"] == "redirect"]
    assert redirect[0]["target_title"] == "测试多方块"


def test_english_multiblock_structure_bullets(tmp_path: Path) -> None:
    pages = [
        {
            "pageid": 3,
            "title": "Test Machine",
            "url": "https://wiki.example/wiki/Test_Machine",
            "updated": "2026-12-01T00:00:00Z",
            "wikitext": (
                "{{Infobox Multiblock\n"
                "|name=Test Machine\n"
                "|tier=EV\n"
                "|size=3 x 3 x 3\n"
                "}}\n"
                "The '''Test Machine''' (TM) is a test multiblock.\n"
                "== Construction ==\n"
                "'''Structure'''\n\n"
                "* Controller: Front center\n"
                "* 6 Test Casing\n"
                "* 1+ Energy Hatch\n"
                "'''Wallsharing'''\n"
            ),
        }
    ]
    from scripts.extract_wiki_catalog import _write_jsonl

    snapshot = tmp_path / "wiki_snapshot.jsonl"
    _write_jsonl(snapshot, pages)
    entities, _, summary = build_catalog([snapshot])

    assert summary["multiblocks"] == 1
    record = entities[0].summary()
    assert record["minimum_total_blocks"] == 8
    assert record["has_unbounded_block_quantities"] is True
    assert {item["name"] for item in record["components"]} == {
        "Controller",
        "Test Casing",
        "Energy Hatch",
    }
    assert "TM" in record["aliases"]


def test_quantity_parser_skips_leading_qualifier() -> None:
    minimum, maximum, unbounded, detail = _parse_quantity(",（相同等级）,168,任意位置")
    quantity, _, note = detail.partition("\0")

    assert (minimum, maximum, unbounded) == (168, 168, False)
    assert quantity == "168"
    assert note == "任意位置"


def test_quantity_parser_handles_chinese_minimum_and_tier_variants() -> None:
    minimum, maximum, unbounded, detail = _parse_quantity(",至少7个,参考投影仪")
    assert (minimum, maximum, unbounded) == (7, None, True)
    assert detail.partition("\0")[0] == "至少7"

    minimum, maximum, unbounded, detail = _parse_quantity(
        ",T1/T2:77,T3:292,参考投影仪"
    )
    assert (minimum, maximum, unbounded) == (77, 292, False)
    assert "T1/T2:77" in detail.partition("\0")[0]

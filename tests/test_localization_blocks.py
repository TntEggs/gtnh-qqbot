from __future__ import annotations

import json
from pathlib import Path

from scripts.extract_localization_blocks import build_block_index


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_localization_block_index_and_wiki_link(tmp_path: Path) -> None:
    localization = tmp_path / "localization.jsonl"
    _write(
        localization,
        [
            {
                "key": "gt.blockmachines.machine.test.name",
                "en": "Test Multiblock",
                "zh": "测试多方块",
                "source": "test.jar:lang",
            },
            {
                "key": "tile.test.hatch.name",
                "en": "Test Energy Hatch",
                "zh": "测试能源仓",
                "source": "test.jar:lang",
            },
            {
                "key": "item.test.machinepart.name",
                "en": "Machine Part",
                "zh": "机器零件",
                "source": "test.jar:lang",
            },
            {
                "key": "tile.test.template.name",
                "en": "%s Casing",
                "zh": "%s机械方块",
                "source": "test.jar:lang",
            },
        ],
    )
    aliases = tmp_path / "wiki_aliases.jsonl"
    _write(
        aliases,
        [
            {
                "alias": "Test Multiblock",
                "normalized": "testmultiblock",
                "entity_id": "wiki:test",
                "target_title": "测试多方块",
                "language": "zh",
            }
        ],
    )

    blocks, alias_rows, summary = build_block_index(localization, aliases)

    assert summary["blocks"] == 2
    assert summary["kinds"] == {"functional_block": 1, "machine": 1}
    assert summary["wiki_linked_blocks"] == 1
    assert blocks[0]["wiki_matches"][0]["title"] == "测试多方块"
    assert {row["language"] for row in alias_rows} == {"en", "zh"}


def test_wiki_component_names_are_merged_without_duplicates(tmp_path: Path) -> None:
    localization = tmp_path / "localization.jsonl"
    _write(
        localization,
        [
            {
                "key": "tile.test.casing.name",
                "en": "Test Casing",
                "zh": "测试机械方块",
                "source": "test.jar:lang",
            }
        ],
    )
    multiblocks = tmp_path / "multiblocks.jsonl"
    _write(
        multiblocks,
        [
            {
                "title": "测试机器",
                "components": [
                    {"item_names": ["测试机械方块"], "functional": False},
                    {"item_names": ["强化测试框架"], "functional": False},
                    {"item_names": ["输入总线"], "functional": True},
                ],
            }
        ],
    )

    blocks, aliases, summary = build_block_index(
        localization,
        tmp_path / "missing-aliases.jsonl",
        multiblocks,
    )

    assert summary["wiki_component_only_blocks"] == 2
    assert {row["zh_name"] for row in blocks} == {
        "测试机械方块",
        "强化测试框架",
        "输入总线",
    }
    assert any(row["kind"] == "frame" for row in blocks)
    assert any(row["kind"] == "functional_block" for row in blocks)
    assert len(aliases) == 4

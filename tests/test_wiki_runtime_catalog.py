from __future__ import annotations

from pathlib import Path

from src.base_advisor.runtime import BaseSituationAdvisor
from src.base_advisor.wiki_catalog import WikiCatalog

ROOT = Path(__file__).resolve().parents[1]


def _advisor() -> BaseSituationAdvisor:
    return BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
        wiki_catalog_dir=ROOT / "knowledge",
    )


def test_structured_catalog_resolves_aliases_and_renders_component_counts() -> None:
    catalog = WikiCatalog(
        multiblock_path=ROOT / "knowledge" / "gtnh_wiki_multiblocks.jsonl",
        alias_path=ROOT / "knowledge" / "gtnh_wiki_aliases.jsonl",
        block_alias_path=ROOT / "knowledge" / "gtnh_block_aliases.jsonl",
    )

    comet = catalog.resolve_alias_multiblock("抽奖机要什么方块")
    assert comet is not None
    assert comet["title"] == "COMET-紧凑式回旋加速器"
    assert comet["size"] == "15×3×15"

    component_line = catalog.resolve_alias_multiblock("部装要多少方块")
    assert component_line is not None
    assert component_line["title"] == "部件装配线"
    rendered = catalog.render_structure(component_line)
    assert "尺寸：33×9×10" in rendered
    assert "强化镀铱机械方块：516-646" in rendered
    assert "能源仓：1+" in rendered
    assert "输入总线：1-8" in rendered
    assert "不能把所有上限直接相加" in rendered


def test_runtime_prefers_structured_structure_data_without_ae() -> None:
    advisor = _advisor()
    result = advisor.diagnose(text="部装要多少方块")
    answer = result["diagnosis"]["answer"]

    assert result["mode"] == "knowledge"
    assert result["route"]["task_type"] == "mechanics"
    assert result["route"]["scan_ae"] is False
    assert result["route"]["structured_catalog_match"]["title"] == "部件装配线"
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "尺寸：33×9×10" in answer
    assert "强化镀铱机械方块：516-646" in answer
    assert "能源仓：1+" in answer


def test_wiki_alias_index_routes_nickname_questions_to_knowledge() -> None:
    advisor = _advisor()
    structure = advisor.diagnose(text="抽奖机要什么方块")
    structure_answer = structure["diagnosis"]["answer"]
    assert structure["route"]["task_type"] == "mechanics"
    assert structure["route"]["scan_ae"] is False
    assert "COMET-紧凑式回旋加速器" in structure_answer
    assert "尺寸：15×3×15" in structure_answer

    entity_route = advisor._semantic_route("抽奖机是什么")
    assert entity_route["route"] == "knowledge"
    assert entity_route["semantic_task"] == "mechanics"
    assert entity_route["scan_ae"] is False
    assert entity_route["entities"] == ["COMET-紧凑式回旋加速器"]

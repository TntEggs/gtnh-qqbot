from __future__ import annotations

from pathlib import Path

from src.base_advisor.runtime import BaseSituationAdvisor
from src.tools.gtnh_calculator_registry import CalculatorRegistry

ROOT = Path(__file__).resolve().parents[1]


def test_calculator_registry_contains_multiple_calculator_families() -> None:
    registry = CalculatorRegistry(ROOT / "knowledge" / "gtnh_calculators.json")

    assert registry.schema == "gtnh_calculator_registry.v1"
    assert registry.version == "2.9"
    assert len(registry.entries) >= 10
    kinds = {entry.kind for entry in registry.entries}
    assert {
        "local_deterministic",
        "wiki_calculator",
        "external_planner",
        "spreadsheet",
        "in_game_tool",
    } <= kinds


def test_calculator_registry_routes_the_most_specific_alias() -> None:
    registry = CalculatorRegistry(ROOT / "knowledge" / "gtnh_calculators.json")

    machine = registry.resolve("机器产速计算器怎么填并行")
    parallel = registry.resolve("并行计算器怎么用")
    beam = registry.resolve("束流通用计算器支持哪个版本")

    assert machine is not None and machine.id == "machine_throughput"
    assert parallel is not None and parallel.id == "parallel_throughput"
    assert beam is not None and beam.id == "beam_calculator"
    assert "beta-3" in beam.caveat


def test_calculator_catalog_lists_entries_and_versions() -> None:
    registry = CalculatorRegistry(ROOT / "knowledge" / "gtnh_calculators.json")

    assert registry.is_catalog_query("GTNH有哪些计算器")
    catalog = registry.render_catalog()
    assert "机器产速计算器" in catalog
    assert "GTNH Planner 2.9" in catalog
    assert "束流通用计算器" in catalog
    assert "污染模拟计算器" in catalog


def test_runtime_routes_specific_calculator_without_ae_or_llm_math() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    result = advisor.diagnose(text="机器产速计算器怎么用")
    answer = result["diagnosis"]["answer"]

    assert result["mode"] == "knowledge"
    assert result["route"]["scan_ae"] is False
    assert result["route"]["deterministic_calculator"]["name"] == "machine_throughput"
    assert result["route"]["calculator_routing"]["entry"]["id"] == "machine_throughput"
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "能源仓等级与电流" in answer
    assert "https://gtnh.huijiwiki.com/wiki/机器产速计算器" in answer

from __future__ import annotations

from src.tools.gtnh_calculator import (
    EnergyHatch,
    calculate_ebf,
    format_ebf_calculation,
    parse_ebf_calculation_question,
)


def test_ebf_naquadah_alloy_zpm_aluminium_overclock() -> None:
    result = calculate_ebf(
        recipe_tier="MV",
        recipe_eu_t=120,
        recipe_seconds=60,
        recipe_heat_k=1_300,
        coil="硅岩合金",
        energy_hatches=(EnergyHatch("ZPM"),),
    )

    assert result["feasible"] is True
    assert result["heat_k"] == 8_601
    assert result["heat_excess_k"] == 7_301
    assert result["energy_discounts"] == 8
    assert result["perfect_overclocks"] == 4
    assert result["imperfect_overclocks"] == 1
    assert result["total_overclocks"] == 5
    assert result["exact_ticks"] == 2.34375
    assert result["displayed_seconds"] == 0.117188


def test_ebf_calculation_reports_insufficient_rated_power() -> None:
    result = calculate_ebf(
        recipe_tier="EV",
        recipe_eu_t=8_000,
        recipe_seconds=20,
        recipe_heat_k=2_000,
        coil="白铜",
        energy_hatches=(EnergyHatch("HV"),),
    )

    assert result["feasible"] is False
    assert "额定功率不足" in result["reason"]


def test_ebf_question_parser_resolves_preset_alias_and_hatch() -> None:
    parsed = parse_ebf_calculation_question(
        "EBF白铜MV烧铝的配方用ZPM+硅岩合金线圈速度"
    )

    assert parsed is not None
    assert parsed["preset"] == "mv_aluminium"
    assert parsed["missing"] == []
    assert parsed["inputs"] == {
        "recipe_tier": "MV",
        "recipe_eu_t": 120.0,
        "recipe_seconds": 60.0,
        "recipe_heat_k": 1_300,
        "coil": "硅岩合金",
        "energy_hatches": ["ZPM"],
    }


def test_ebf_question_parser_reports_missing_inputs_instead_of_guessing() -> None:
    parsed = parse_ebf_calculation_question(
        "EBF用ZPM和硅岩合金线圈算一下某个MV配方要多久"
    )

    assert parsed is not None
    assert "配方 EU/t" in parsed["missing"]
    assert "配方原始耗时" in parsed["missing"]
    assert "配方所需炉温 K" in parsed["missing"]


def test_ebf_calculation_answer_contains_actual_speed_and_cost() -> None:
    parsed = parse_ebf_calculation_question(
        "EBF白铜MV烧铝的配方用ZPM+硅岩合金线圈速度"
    )
    assert parsed is not None
    inputs = parsed["inputs"]
    result = calculate_ebf(
        recipe_tier=str(inputs["recipe_tier"]),
        recipe_eu_t=float(inputs["recipe_eu_t"]),
        recipe_seconds=float(inputs["recipe_seconds"]),
        recipe_heat_k=int(inputs["recipe_heat_k"]),
        coil=str(inputs["coil"]),
        energy_hatches=tuple(
            EnergyHatch(str(tier)) for tier in inputs["energy_hatches"]
        ),
    )

    answer = format_ebf_calculation(result, coil=str(inputs["coil"]))
    assert "0.11719 秒" in answer
    assert "4 次完美超频" in answer
    assert "1 次普通有损超频" in answer
    assert "81521.103 EU/t" in answer

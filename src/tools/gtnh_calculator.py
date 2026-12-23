"""Deterministic GTNH calculations that should not be delegated to an LLM."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

VOLTAGE_TIERS: tuple[tuple[str, int], ...] = (
    ("ULV", 8),
    ("LV", 32),
    ("MV", 128),
    ("HV", 512),
    ("EV", 2_048),
    ("IV", 8_192),
    ("LuV", 32_768),
    ("ZPM", 131_072),
    ("UV", 524_288),
    ("UHV", 2_097_152),
    ("UEV", 8_388_608),
    ("UIV", 33_554_432),
    ("UMV", 134_217_728),
    ("UXV", 536_870_912),
)
VOLTAGE_BY_NAME = {name.casefold(): voltage for name, voltage in VOLTAGE_TIERS}
TIER_ORDER = {name.casefold(): index for index, (name, _) in enumerate(VOLTAGE_TIERS)}

COIL_HEAT = {
    "cupronickel": 1_801,
    "白铜": 1_801,
    "kanthal": 2_701,
    "坎塔尔": 2_701,
    "nichrome": 3_601,
    "镍铬": 3_601,
    "tpv": 4_501,
    "tpv-alloy": 4_501,
    "hss-g": 5_401,
    "高速钢-g": 5_401,
    "hss-s": 6_301,
    "高速钢-s": 6_301,
    "naquadah": 7_201,
    "硅岩": 7_201,
    "naquadah alloy": 8_101,
    "硅岩合金": 8_101,
    "trinium": 9_001,
    "三元金属": 9_001,
}

EBF_RECIPE_PRESETS: dict[str, dict[str, Any]] = {
    "mv_aluminium": {
        "recipe_tier": "MV",
        "recipe_eu_t": 120,
        "recipe_seconds": 60,
        "recipe_heat_k": 1_300,
        "source": "GTNH MV aluminium EBF baseline used by the question bank",
    },
}

_TIER_NAMES = tuple(
    sorted((name for name, _ in VOLTAGE_TIERS), key=len, reverse=True)
)
_TIER_PATTERN = "|".join(re.escape(name) for name in _TIER_NAMES)
_COIL_NAMES = tuple(sorted(COIL_HEAT, key=len, reverse=True))
_COIL_PATTERN = "|".join(re.escape(name) for name in _COIL_NAMES)
_EBF_MACHINE = re.compile(r"(?<![A-Za-z0-9])(?:EBF|Electric\s+Blast\s+Furnace)(?![A-Za-z0-9])|工业高炉|电力高炉|高炉", re.I)
_EBF_CALCULATION_CUE = re.compile(
    r"(?:耗时|时间|多久|速度|提速|加速|超频|多少秒|多少\s*tick|几秒|"
    r"EU\s*/?\s*t|算一下|计算|最后多快)",
    re.I,
)


@dataclass(frozen=True)
class EnergyHatch:
    tier: str
    amps: float | None = None

    @property
    def voltage(self) -> int:
        try:
            return VOLTAGE_BY_NAME[self.tier.casefold()]
        except KeyError as error:
            raise ValueError(f"Unknown voltage tier: {self.tier}") from error


def _number(value: str) -> float:
    return float(value.replace(",", "").replace("，", ""))


def parse_ebf_calculation_question(text: str) -> dict[str, Any] | None:
    """Extract explicit EBF calculation inputs from a natural-language question.

    Returns ``None`` when this is not a calculation-shaped EBF question. When it
    is calculation-shaped, the returned ``missing`` list identifies inputs that
    must be supplied instead of guessing them.
    """
    value = str(text or "").strip()
    if not _EBF_MACHINE.search(value) or not _EBF_CALCULATION_CUE.search(value):
        return None

    preset_name = ""
    preset: dict[str, Any] = {}
    if re.search(
        r"(?<![A-Za-z])MV(?![A-Za-z]).{0,10}(?:烧|加工|处理|冶炼).{0,4}铝|"
        r"铝.{0,8}(?:配方|烧制).{0,8}(?<![A-Za-z])MV(?![A-Za-z])",
        value,
        re.I,
    ):
        preset_name = "mv_aluminium"
        preset = EBF_RECIPE_PRESETS[preset_name]

    recipe_match = re.search(
        rf"(?:配方|烧|加工|处理|冶炼).{{0,12}}?(?<![A-Za-z])({_TIER_PATTERN})(?!级)(?![A-Za-z])|"
        rf"(?<![A-Za-z])({_TIER_PATTERN})(?:级|阶段)?\s*(?:的)?\s*(?:配方|烧|加工|处理)",
        value,
        re.I,
    )
    recipe_tier = (
        str(preset.get("recipe_tier") or "")
        or (
            next((item for item in recipe_match.groups() if item), "")
            if recipe_match
            else ""
        )
    )

    eu_match = re.search(
        r"([0-9][0-9,，]*(?:\.[0-9]+)?)\s*(?:EU\s*/?\s*t|EUt)\b",
        value,
        re.I,
    )
    seconds_match = re.search(
        r"([0-9][0-9,，]*(?:\.[0-9]+)?)\s*(?:秒|s\b|sec\b)",
        value,
        re.I,
    )
    minutes_match = re.search(
        r"([0-9][0-9,，]*(?:\.[0-9]+)?)\s*(?:分钟|min\b)",
        value,
        re.I,
    )
    heat_match = re.search(
        r"(?:炉温|热量|温度|heat)?\s*([0-9][0-9,，]*)\s*[Kk]\b",
        value,
    )
    coil_match = re.search(
        rf"({_COIL_PATTERN})\s*(?:加热)?线圈",
        value,
        re.I,
    )
    coil = (
        coil_match.group(1)
        if coil_match
        else "硅岩合金"
        if "硅岩合金线圈" in value
        else ""
    )

    hatch_tiers: list[str] = []
    hatch_patterns = (
        rf"(?<![A-Za-z])({_TIER_PATTERN})\s*(?:级|阶段)?\s*(?:普通)?\s*能源仓",
        rf"(?<![A-Za-z])({_TIER_PATTERN})\s*(?:[+＋]|和|与|及)\s*[^，。；;]{{0,24}}?线圈",
    )
    for pattern in hatch_patterns:
        for match in re.finditer(pattern, value, re.I):
            tier = next(
                (
                    name
                    for name in _TIER_NAMES
                    if name.casefold() == match.group(1).casefold()
                ),
                match.group(1),
            )
            if tier not in hatch_tiers:
                hatch_tiers.append(tier)

    recipe_eu_t = (
        float(preset["recipe_eu_t"])
        if preset
        else _number(eu_match.group(1))
        if eu_match
        else None
    )
    recipe_seconds = (
        float(preset["recipe_seconds"])
        if preset
        else _number(minutes_match.group(1)) * 60
        if minutes_match
        else _number(seconds_match.group(1))
        if seconds_match
        else None
    )
    recipe_heat_k = (
        int(preset["recipe_heat_k"])
        if preset
        else int(_number(heat_match.group(1)))
        if heat_match
        else None
    )

    missing = []
    if not recipe_tier:
        missing.append("配方电压等级（如 MV）")
    if recipe_eu_t is None:
        missing.append("配方 EU/t")
    if recipe_seconds is None:
        missing.append("配方原始耗时")
    if recipe_heat_k is None:
        missing.append("配方所需炉温 K")
    if not coil:
        missing.append("加热线圈等级")
    if not hatch_tiers:
        missing.append("能源仓电压等级和数量")
    return {
        "kind": "ebf",
        "preset": preset_name or None,
        "inputs": {
            "recipe_tier": recipe_tier,
            "recipe_eu_t": recipe_eu_t,
            "recipe_seconds": recipe_seconds,
            "recipe_heat_k": recipe_heat_k,
            "coil": coil,
            "energy_hatches": list(hatch_tiers),
        },
        "missing": missing,
        "source": preset.get("source"),
    }


def format_ebf_calculation(result: dict[str, Any], *, coil: str) -> str:
    """Render a calculator result as a concise Chinese mechanism answer."""
    if not result.get("feasible"):
        return (
            f"这组参数下 EBF 不能运行目标配方：{result.get('reason', '条件不足')}。"
            f"当前线圈炉温约 {result.get('heat_k', '未知')} K，"
            f"能源仓额定功率约 {result.get('rated_power_eu_t', '未知')} EU/t。"
            "先补齐供电或达到配方炉温，再讨论进一步超频。"
        )
    ticks = float(result["displayed_ticks"])
    exact_ticks = float(result["exact_ticks"])
    parallel = int(result["effective_parallel_when_below_1_tick"])
    tick_note = ""
    if parallel > 1:
        tick_note = (
            f"\n配方理论耗时 {exact_ticks:.5f} tick，低于 1 tick 的显示下限；"
            f"这表示当前供电足以同时处理约 {parallel} 批，"
            "实际吞吐还受输入、输出和多台物理并行限制。"
        )
    return (
        f"按这组参数计算：{coil}线圈基础炉温约 "
        f"{result['coil_base_heat_k']} K，加上能源仓炉温加成后约 "
        f"{result['heat_k']} K；相对配方 {result['recipe_heat_k']} K 富余 "
        f"{result['heat_excess_k']} K。\n"
        f"共有 {result['total_overclocks']} 次超频，其中 "
        f"{result['perfect_overclocks']} 次完美超频、"
        f"{result['imperfect_overclocks']} 次普通有损超频；"
        f"最终约 {ticks:.5f} tick（{result['displayed_seconds']:.5f} 秒），"
        f"耗电约 {result['final_power_eu_t']:.3f} EU/t。"
        f"{tick_note}\n"
        "提速顺序仍是先确认稳定供电和维护，再用可承受电压超频；"
        "线圈主要用于达到配方炉温门槛，不是无条件的速度升级。"
    )


def _tier(value: str) -> int:
    try:
        return TIER_ORDER[value.casefold()]
    except KeyError as error:
        raise ValueError(f"Unknown voltage tier: {value}") from error


def _regular_hatch_rated_power(
    hatches: tuple[EnergyHatch, ...],
) -> int:
    if not hatches:
        raise ValueError("At least one energy hatch is required")
    if len(hatches) == 1 and hatches[0].amps is None:
        return int(hatches[0].voltage)
    return sum(
        int(hatch.voltage * (hatch.amps if hatch.amps is not None else 2))
        for hatch in hatches
    )


def calculate_ebf(
    *,
    recipe_tier: str,
    recipe_eu_t: float,
    recipe_seconds: float,
    recipe_heat_k: int,
    coil: str,
    energy_hatches: tuple[EnergyHatch, ...],
    gas_time_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Calculate EBF heat bonuses and feasible overclocks."""
    try:
        coil_heat = COIL_HEAT[coil.strip().casefold()]
    except KeyError as error:
        raise ValueError(f"Unknown EBF heating coil: {coil}") from error
    if not energy_hatches:
        raise ValueError("At least one energy hatch is required")
    if gas_time_multiplier <= 0:
        raise ValueError("gas_time_multiplier must be positive")

    average_voltage = sum(hatch.voltage for hatch in energy_hatches) / len(
        energy_hatches
    )
    energy_tier = max(1, math.ceil(math.log(average_voltage / 8, 4)))
    heat_k = coil_heat + 100 * (energy_tier - 2)
    heat_excess = max(0, heat_k - recipe_heat_k)
    energy_discounts = heat_excess // 900
    heat_perfect_candidates = heat_excess // 1_800
    discount = 0.95**energy_discounts

    rated_power = _regular_hatch_rated_power(energy_hatches)
    voltage_level = int(4 * average_voltage)
    recipe_voltage = VOLTAGE_BY_NAME[recipe_tier.casefold()]
    voltage_overclock_cap = max(
        0,
        math.floor(math.log(voltage_level / recipe_voltage, 4) + 1e-12),
    )
    discounted_power = recipe_eu_t * discount
    power_overclock_cap = (
        math.floor(math.log(rated_power / discounted_power, 4) + 1e-12)
        if rated_power >= discounted_power
        else -1
    )
    if power_overclock_cap < 0:
        return {
            "feasible": False,
            "reason": "额定功率不足，无法运行该配方",
            "heat_k": heat_k,
            "heat_excess_k": heat_excess,
            "rated_power_eu_t": rated_power,
            "voltage_level_eu_t": voltage_level,
        }
    total_overclocks = min(voltage_overclock_cap, power_overclock_cap)
    perfect_overclocks = min(heat_perfect_candidates, total_overclocks)
    imperfect_overclocks = total_overclocks - perfect_overclocks
    speed_divider = (4**perfect_overclocks) * (2**imperfect_overclocks)
    exact_ticks = recipe_seconds * 20 / gas_time_multiplier / speed_divider
    effective_parallel = max(1, math.ceil(1 / exact_ticks)) if exact_ticks < 1 else 1
    displayed_ticks = max(1.0, exact_ticks)
    final_power = discounted_power * (4**total_overclocks)
    return {
        "feasible": True,
        "coil_base_heat_k": coil_heat,
        "energy_tier": energy_tier,
        "heat_k": heat_k,
        "recipe_heat_k": recipe_heat_k,
        "heat_excess_k": heat_excess,
        "energy_discounts": energy_discounts,
        "discount_multiplier": round(discount, 8),
        "rated_power_eu_t": rated_power,
        "voltage_level_eu_t": voltage_level,
        "voltage_overclock_cap": voltage_overclock_cap,
        "power_overclock_cap": power_overclock_cap,
        "total_overclocks": total_overclocks,
        "perfect_overclocks": perfect_overclocks,
        "imperfect_overclocks": imperfect_overclocks,
        "final_power_eu_t": round(final_power, 3),
        "exact_ticks": round(exact_ticks, 6),
        "displayed_ticks": round(displayed_ticks, 6),
        "displayed_seconds": round(displayed_ticks / 20, 6),
        "effective_parallel_when_below_1_tick": effective_parallel,
    }

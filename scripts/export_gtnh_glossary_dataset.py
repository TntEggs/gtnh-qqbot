"""Export GTNH glossary / alias data for retrieval and SFT training.

The exporter combines four sources:

1. ``knowledge/gtnh_wiki_entities.jsonl`` — canonical titles, kinds, stages.
2. ``knowledge/gtnh_wiki_aliases.jsonl`` — explicit abbreviations and nicknames.
3. ``knowledge/gtnh_common_aliases.jsonl`` — hand-curated community aliases.
4. ``docs/gtnh-slang-glossary.md`` — curated Chinese short forms and slang.

Outputs are written under ``datasets/gtnh_glossary_v1`` by default:

* ``aliases.jsonl`` — one flat record per alias/target/type.
* ``targets.jsonl`` — one record per target with all known aliases.
* ``ambiguous.jsonl`` — aliases that resolve to more than one target.
* ``train.jsonl`` / ``validation.jsonl`` / ``test.jsonl`` — chat-style SFT rows.
* ``glossary.csv`` — flat table for manual inspection.
* ``manifest.json`` — counts, sources, split policy and output hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT = (
    "你是专用的 GTNH 2.9 助手。使用简体中文回答，必要英文名和缩写可保留。"
    "先直接解决玩家问题，再给依据和下一步。只使用模型知识或本轮 Wiki 证据，"
    "不编造物品、配方、结构数量、机器状态或版本信息。"
)

GLOSSARY_SYSTEM_PROMPT = (
    "你是 GTNH 2.9 的中文术语助手。回答术语时优先给出：中文全称、英文名、"
    "常用缩写、出现阶段和机器类型；遇到歧义先列出可能项并要求澄清。"
    "只使用本轮术语表提供的事实，不编造配方、结构数量或机制细节。"
)

CJK_RE = re.compile(r"[\u3400-\u9fff]")
ABBR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9+\-_/\.]{1,19}$")
TRAILING_ABBR_RE = re.compile(r"^(.*?)\s+([A-Z][A-Za-z0-9+\-_/\.]{1,15})$")
VERSION_SUFFIX_RE = re.compile(r"/\d+(?:\.\d+)*$")

# GTNH 2.9 uses 15 voltage tiers (0-14). UMV sits between UIV and UXV.
VOLTAGE_TIERS: list[dict[str, Any]] = [
    {"tier": "ULV", "english": "Ultra Low Voltage", "zh": "极低压", "eu": 8},
    {"tier": "LV", "english": "Low Voltage", "zh": "低压", "eu": 32},
    {"tier": "MV", "english": "Medium Voltage", "zh": "中压", "eu": 128},
    {"tier": "HV", "english": "High Voltage", "zh": "高压", "eu": 512},
    {"tier": "EV", "english": "Extreme Voltage", "zh": "超高压", "eu": 2_048},
    {"tier": "IV", "english": "Insane Voltage", "zh": "极高压", "eu": 8_192},
    {"tier": "LuV", "english": "Ludicrous Voltage", "zh": "LuV", "eu": 32_768},
    {"tier": "ZPM", "english": "Zero Point Module", "zh": "零点模块", "eu": 131_072},
    {"tier": "UV", "english": "Ultimate Voltage", "zh": "极限电压", "eu": 524_288},
    {"tier": "UHV", "english": "Highly Ultimate Voltage", "zh": "UHV", "eu": 2_097_152},
    {"tier": "UEV", "english": "Extremely Ultimate Voltage", "zh": "UEV", "eu": 8_388_608},
    {"tier": "UIV", "english": "Insanely Ultimate Voltage", "zh": "UIV", "eu": 33_554_432},
    {"tier": "UMV", "english": "Mega Ultimate Voltage", "zh": "UMV", "eu": 134_217_728},
    {"tier": "UXV", "english": "Extended Mega Ultimate Voltage", "zh": "UXV", "eu": 536_870_912},
    {"tier": "MAX", "english": "Maximum Voltage", "zh": "最高电压", "eu": 2_147_483_648},
]

KIND_ZH = {
    "multiblock": "多方块机器",
    "item": "物品",
    "material": "材料",
    "entity": "实体",
    "version": "版本条目",
    "dimension": "维度",
    "quest": "任务",
    "study": "研究条目",
    "achievement": "成就",
    "mod": "模组",
    "component": "结构部件",
    "mechanic": "机制",
    "unit": "单位",
    "slang": "社区用语",
    "voltage": "电压等级",
}


def stable_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def clean_cell(value: str) -> str:
    text = str(value or "").strip()
    text = text.replace("**", "").replace("`", "")
    text = text.strip("*").strip()
    return re.sub(r"\s+", " ", text)


def is_cjk(value: str) -> bool:
    return bool(CJK_RE.search(value))


def useful_alias(value: str, alias_type: str) -> bool:
    alias = clean_cell(value)
    if len(alias) < 2 or len(alias) > 60:
        return False
    if VERSION_SUFFIX_RE.search(alias):
        return False
    if alias in {"—", "-", "无", "N/A"}:
        return False
    if not re.search(r"[A-Za-z0-9\u3400-\u9fff]", alias):
        return False
    if is_cjk(alias):
        return True
    if alias_type in {"abbreviation", "nickname", "community_nickname"}:
        return True
    return bool(ABBR_RE.fullmatch(alias))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_target_cell(
    cell: str,
    known_titles: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Split ``真空冷冻机 VF`` or ``A / B`` into (target, abbreviation) pairs."""

    text = clean_cell(cell)
    if not text:
        return []
    known = known_titles or set()
    parts = [
        part.strip()
        for part in re.split(r"\s*/\s*|、|；", text)
        if part.strip() and not part.strip().startswith("也指")
    ]
    parsed: list[tuple[str, str]] = []
    for part in parts:
        if part in known:
            parsed.append((part, ""))
            continue
        match = TRAILING_ABBR_RE.match(part)
        if match and (not known or match.group(1).strip() in known):
            parsed.append((match.group(1).strip(), match.group(2).strip()))
        else:
            parsed.append((part, ""))
    return [(target, abbr) for target, abbr in parsed if target and target != "—"]


def split_aliases(cell: str) -> list[str]:
    text = clean_cell(cell)
    if not text:
        return []
    return [
        part.strip()
        for part in re.split(r"\s*/\s*", text)
        if part.strip()
    ]


def load_entities() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    by_title: dict[str, dict[str, Any]] = {}
    by_base: dict[str, dict[str, Any]] = {}
    by_english: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(ROOT / "knowledge/gtnh_wiki_entities.jsonl"):
        title = str(row.get("title") or "").strip()
        base = str(row.get("base_title") or title).strip()
        english = str(row.get("english_name") or "").strip()
        if title:
            by_title[title] = row
        if base:
            by_base[base] = row
        if english:
            existing = by_english.get(english)
            if existing is None or (
                is_cjk(title) and not is_cjk(str(existing.get("title") or ""))
            ):
                by_english[english] = row
    return by_title, by_base, by_english


def target_meta(
    target: str,
    by_title: dict[str, dict[str, Any]],
    by_base: dict[str, dict[str, Any]],
    by_english: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    text = clean_cell(target)
    if not text:
        return {}
    candidates = [
        text,
        VERSION_SUFFIX_RE.sub("", text),
        text.replace(" ", ""),
        VERSION_SUFFIX_RE.sub("", text).replace(" ", ""),
    ]
    for candidate in candidates:
        ordered = (
            (by_title, by_base, by_english)
            if is_cjk(candidate)
            else (by_english, by_title, by_base)
        )
        for mapping in ordered:
            if candidate in mapping:
                return mapping[candidate]
    return {}


def parse_markdown_tables(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    section = ""
    subsection = ""
    header: list[str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            section = line[3:].strip()
            subsection = ""
            header = None
            continue
        if line.startswith("### "):
            subsection = line[4:].strip()
            header = None
            continue
        if not line.startswith("|"):
            header = None
            continue
        cells = [clean_cell(cell) for cell in line.strip("|").split("|")]
        if not cells:
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        if header is None:
            header = cells
            continue
        rows.append(
            {
                "section": section,
                "subsection": subsection,
                "header": header,
                "cells": cells,
            }
        )
    return rows


def doc_records(
    by_title: dict[str, dict[str, Any]],
    by_base: dict[str, dict[str, Any]],
    by_english: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    path = ROOT / "docs/gtnh-slang-glossary.md"
    records: list[dict[str, Any]] = []
    known_titles = set(by_title) | set(by_base) | set(by_english)
    mod_map: dict[str, str] = {}
    mod_defaults = {
        "应用能源": "Applied Energistics 2",
        "工业时代": "IndustrialCraft 2",
        "神秘时代": "Thaumcraft 4",
        "血魔法": "Blood Magic",
        "植物魔法": "Botania",
        "林业": "Forestry",
        "铁路": "Railcraft",
        "建筑": "BuildCraft",
        "匠魂": "Tinkers' Construct",
        "末影接口": "Ender IO",
        "星系": "Galacticraft",
        "星系空间": "GalaxySpace",
        "龙之研究": "Draconic Evolution",
        "无尽": "Avaritia",
        "额外实用": "Extra Utilities",
        "禁忌魔法": "Forbidden Magic",
        "神秘工匠": "Thaumic Tinkerer",
        "巫术": "Witchery",
        "魔法艺术": "Ars Magica 2",
    }
    for row in parse_markdown_tables(path):
        section = row["section"]
        subsection = row["subsection"]
        cells: list[str] = row["cells"]
        if len(cells) < 2:
            continue

        def emit(
            alias: str,
            target: str = "",
            alias_type: str = "glossary",
            language: str = "zh",
            description: str = "",
            abbreviation: str = "",
            stage: str = "",
            ambiguous: bool = False,
        ) -> None:
            aliases = split_aliases(alias) or [clean_cell(alias)]
            targets = split_target_cell(target, known_titles) if target else [("", "")]
            if not targets:
                targets = [("", "")]
            for one_target, parsed_abbr in targets:
                meta = target_meta(one_target, by_title, by_base, by_english) if one_target else {}
                for one_alias in aliases:
                    if not one_alias:
                        continue
                    records.append(
                        {
                            "alias": one_alias,
                            "alias_type": alias_type,
                            "language": language,
                            "target": one_target or str(meta.get("title") or ""),
                            "target_base": str(meta.get("base_title") or one_target),
                            "english": str(meta.get("english_name") or ""),
                            "abbreviation": abbreviation or parsed_abbr,
                            "stage": stage or str(meta.get("stage") or ""),
                            "kind": str(meta.get("kind") or ""),
                            "description": description,
                            "ambiguous": ambiguous,
                            "source": "docs/gtnh-slang-glossary.md",
                            "url": str(meta.get("url") or ""),
                        }
                    )

        if section.startswith("1. 整合包"):
            if len(cells) > 2:
                mod_map[cells[2].split("；", 1)[0].strip()] = cells[1]
            emit(cells[0], cells[1], "mod_abbreviation", "en", cells[2] if len(cells) > 2 else "")
        elif section.startswith("2. 电压"):
            # Voltage rows are emitted separately from VOLTAGE_TIERS.
            continue
        elif section.startswith("3. 电力"):
            emit(cells[0], "", "mechanic_term", "zh", cells[1])
        elif section.startswith("4. 多方块"):
            for target, _ in split_target_cell(cells[2], known_titles):
                emit(cells[0], target, "machine_abbreviation", "zh", "")
        elif section.startswith("5. 仓"):
            emit(cells[0], cells[1], "component_term", "zh", cells[2] if len(cells) > 2 else "")
        elif section.startswith("6. 材料"):
            emit(cells[0], cells[1], "item_form_term", "zh", cells[2] if len(cells) > 2 else "")
        elif section.startswith("7. 玩法"):
            emit(cells[0], "", "slang", "zh", cells[1])
        elif section.startswith("8. 故障"):
            emit(cells[0], "", "fault_slang", "zh", cells[1])
        elif section.startswith("9. 易混"):
            detail = cells[1]
            if len(cells) > 2 and cells[2]:
                detail += f"；{cells[2]}"
            emit(cells[0], "", "ambiguous_abbreviation", "zh", detail, ambiguous=True)
        elif section.startswith("10. 单位"):
            emit(cells[0], "", "unit", "zh", cells[1])
        elif subsection.startswith("11.1"):
            for target, abbr in split_target_cell(cells[1], known_titles):
                emit(cells[0], target, "zh_machine_short", "zh", cells[2] if len(cells) > 2 else "", abbr)
        elif subsection.startswith("11.2"):
            for target, abbr in split_target_cell(cells[1], known_titles):
                emit(cells[0], target, "zh_item_short", "zh", cells[2] if len(cells) > 2 else "", abbr)
        elif subsection.startswith("11.4"):
            emit(
                cells[0],
                mod_map.get(cells[1]) or mod_defaults.get(cells[1]) or cells[1],
                "mod_zh_short",
                "zh",
            )
        elif subsection.startswith("11.5"):
            emit(cells[0], cells[1], "ae2_zh_short", "zh")
        elif subsection.startswith("11.7"):
            detail = cells[1]
            if len(cells) > 2 and cells[2]:
                detail += f"；{cells[2]}"
            emit(cells[0], "", "ambiguous_zh_short", "zh", detail, ambiguous=True)
        elif section.startswith("12. 装配"):
            emit(
                cells[0],
                cells[1],
                "assembly_short",
                "zh",
                cells[4] if len(cells) > 4 else "",
                cells[2] if len(cells) > 2 else "",
                cells[3] if len(cells) > 3 else "",
            )
        elif section.startswith("13. 净化"):
            emit(cells[0], cells[1], "purification_water_short", "zh", "", cells[2] if len(cells) > 2 else "")
        elif section.startswith("14. 高频"):
            note = cells[2] if len(cells) > 2 else ""
            alias_type = "meme_alias" if ("梗" in note or "粗俗" in note) else "community_nickname"
            emit(cells[0], cells[1], alias_type, "zh", note if alias_type == "meme_alias" else "")
    return records


def wiki_alias_records(
    by_title: dict[str, dict[str, Any]],
    by_base: dict[str, dict[str, Any]],
    by_english: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in read_jsonl(ROOT / "knowledge/gtnh_wiki_aliases.jsonl"):
        alias = str(row.get("alias") or "").strip()
        target = str(row.get("target_base_title") or row.get("target_title") or "").strip()
        alias_type = str(row.get("alias_type") or "wiki_alias")
        target = VERSION_SUFFIX_RE.sub("", target)
        if not alias or not target:
            continue
        if not useful_alias(alias, alias_type):
            continue
        targets = [
            part.strip()
            for part in re.split(r"\s+/\s+|、", target)
            if part.strip()
        ] or [target]
        for one_target in targets:
            meta = target_meta(one_target, by_title, by_base, by_english)
            records.append(
                {
                    "alias": clean_cell(alias),
                    "alias_type": alias_type,
                    "language": str(row.get("language") or "zh"),
                    "target": str(meta.get("title") or one_target),
                    "target_base": str(meta.get("base_title") or one_target),
                    "english": str(meta.get("english_name") or ""),
                    "abbreviation": alias if alias_type == "abbreviation" and ABBR_RE.fullmatch(alias) else "",
                    "stage": str(meta.get("stage") or ""),
                    "kind": str(meta.get("kind") or ""),
                    "description": "",
                    "ambiguous": bool(row.get("ambiguous")),
                    "source": "knowledge/gtnh_wiki_aliases.jsonl",
                    "url": str(row.get("url") or meta.get("url") or ""),
                }
            )
    return records


def entity_alias_records(
    by_title: dict[str, dict[str, Any]],
    by_base: dict[str, dict[str, Any]],
    by_english: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in read_jsonl(ROOT / "knowledge/gtnh_wiki_entities.jsonl"):
        target = str(row.get("base_title") or row.get("title") or "").strip()
        if not target:
            continue
        kind = str(row.get("kind") or "")
        english = str(row.get("english_name") or "")
        stage = str(row.get("stage") or "")
        url = str(row.get("url") or "")
        preferred = by_english.get(english) if english else None
        if (
            preferred is not None
            and is_cjk(str(preferred.get("title") or ""))
            and not is_cjk(target)
        ):
            target = str(preferred.get("title") or target)
            kind = str(preferred.get("kind") or kind)
            stage = str(preferred.get("stage") or stage)
            url = str(preferred.get("url") or url)
        aliases = row.get("aliases") or []
        if not isinstance(aliases, list):
            continue
        for alias in aliases:
            alias = clean_cell(str(alias))
            if not alias:
                continue
            if alias == target:
                alias_type = "canonical"
            elif english and alias == english:
                alias_type = "english_name"
            elif ABBR_RE.fullmatch(alias) and len(alias) <= 15:
                alias_type = "abbreviation"
            else:
                alias_type = "nickname"
            if not useful_alias(alias, alias_type):
                continue
            records.append(
                {
                    "alias": alias,
                    "alias_type": alias_type,
                    "language": str(row.get("language") or "zh"),
                    "target": target,
                    "target_base": str(row.get("base_title") or target),
                    "english": english,
                    "abbreviation": alias if alias_type == "abbreviation" else "",
                    "stage": stage,
                    "kind": kind,
                    "description": "",
                    "ambiguous": False,
                    "source": "knowledge/gtnh_wiki_entities.jsonl",
                    "url": url,
                }
            )
    return records


def common_alias_records(
    by_title: dict[str, dict[str, Any]],
    by_base: dict[str, dict[str, Any]],
    by_english: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in read_jsonl(ROOT / "knowledge/gtnh_common_aliases.jsonl"):
        alias = str(row.get("alias") or "").strip()
        target = str(row.get("target_base_title") or row.get("target_title") or "").strip()
        alias_type = str(row.get("alias_type") or "community_nickname")
        target = VERSION_SUFFIX_RE.sub("", target)
        if not alias or not target:
            continue
        meta = target_meta(target, by_title, by_base, by_english)
        records.append(
            {
                "alias": clean_cell(alias),
                "alias_type": alias_type,
                "language": str(row.get("language") or "zh"),
                "target": str(meta.get("title") or target),
                "target_base": str(meta.get("base_title") or target),
                "english": str(meta.get("english_name") or ""),
                "abbreviation": "",
                "stage": str(meta.get("stage") or ""),
                "kind": str(meta.get("kind") or ""),
                "description": "",
                "ambiguous": bool(row.get("ambiguous")),
                "source": "knowledge/gtnh_common_aliases.jsonl",
                "url": str(row.get("url") or meta.get("url") or ""),
            }
        )
    return records


def voltage_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, tier in enumerate(VOLTAGE_TIERS):
        records.append(
            {
                "alias": tier["tier"],
                "alias_type": "voltage_tier",
                "language": "en",
                "target": tier["english"],
                "target_base": tier["english"],
                "english": tier["english"],
                "abbreviation": tier["tier"],
                "stage": tier["tier"],
                "kind": "voltage",
                "description": f"{tier['eu']:,} EU/t，第 {index} 级电压",
                "ambiguous": False,
                "skip_ambiguity": True,
                "source": "knowledge/gtnh_localization.jsonl",
                "url": "",
            }
        )
    return records


def merge_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        alias = clean_cell(record.get("alias") or "")
        target = clean_cell(record.get("target") or "")
        alias_type = str(record.get("alias_type") or "glossary")
        if not alias:
            continue
        key = (normalize(alias), normalize(target), alias_type)
        existing = merged.get(key)
        if existing is None:
            merged[key] = record
            continue
        existing["sources"] = sorted(
            set(existing.get("sources") or [existing.get("source") or ""])
            | {record.get("source") or ""}
        )
        for field in ("english", "abbreviation", "stage", "kind", "description", "url"):
            if not existing.get(field) and record.get(field):
                existing[field] = record[field]
        existing["ambiguous"] = bool(existing.get("ambiguous") or record.get("ambiguous"))
    rows = list(merged.values())
    for row in rows:
        row.setdefault("sources", [row.get("source") or ""])
    return rows


def mark_ambiguity(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("skip_ambiguity") or record.get("alias_type") == "voltage_tier":
            continue
        if record.get("kind") in {"study", "version", "achievement"}:
            continue
        groups[normalize(record["alias"])].append(record)

    ambiguous_rows: list[dict[str, Any]] = []
    for normalized, group in groups.items():
        targets: dict[str, dict[str, Any]] = {}
        for record in group:
            target = record.get("target") or ""
            if not target:
                continue
            key = normalize(record.get("target_base") or target)
            current = targets.get(key)
            if current is None:
                targets[key] = {
                    "target": target,
                    "target_base": record.get("target_base") or target,
                    "english": record.get("english") or "",
                    "abbreviation": record.get("abbreviation") or "",
                    "stage": record.get("stage") or "",
                    "kind": record.get("kind") or "",
                }
            else:
                for field in ("english", "abbreviation", "stage", "kind"):
                    if not current.get(field) and record.get(field):
                        current[field] = record[field]
        if len(targets) <= 1:
            continue
        possible = list(targets.values())
        for record in group:
            record["ambiguous"] = True
            record["possible_targets"] = possible
        ambiguous_rows.append(
            {
                "alias": group[0]["alias"],
                "normalized": normalized,
                "possible_targets": possible,
                "sources": sorted({str(record.get("source") or "") for record in group}),
            }
        )
    ambiguous_rows.sort(key=lambda row: (row["normalized"], row["alias"]))
    return records, ambiguous_rows


def identity_answer(record: dict[str, Any]) -> str:
    alias = record["alias"]
    target = record.get("target") or ""
    english = record.get("english") or ""
    abbreviation = record.get("abbreviation") or ""
    stage = record.get("stage") or ""
    kind = record.get("kind") or ""
    description = record.get("description") or ""

    extras: list[str] = []
    if english and english != target:
        extras.append(english)
    if abbreviation:
        extras.append(f"缩写 {abbreviation}")
    if stage:
        extras.append(f"{stage} 阶段")
    if kind:
        extras.append(KIND_ZH.get(kind, kind))

    text = f"「{alias}」是 {target}"
    if extras:
        text += "（" + "，".join(extras) + "）"
    text += "。"
    if description and len(description) <= 160:
        text += description.rstrip("。") + "。"
    return text


def ambiguity_answer(row: dict[str, Any]) -> str:
    alias = row["alias"]
    lines = [f"「{alias}」有歧义，可能指："]
    index = 0
    for target in row["possible_targets"][:6]:
        name = target.get("target") or ""
        if not name:
            continue
        index += 1
        details: list[str] = []
        if target.get("english") and target["english"] != name:
            details.append(target["english"])
        if target.get("abbreviation"):
            details.append(f"缩写 {target['abbreviation']}")
        if target.get("stage"):
            details.append(f"{target['stage']} 阶段")
        if target.get("kind"):
            details.append(KIND_ZH.get(target["kind"], target["kind"]))
        line = f"{index}. {name}"
        if details:
            line += "（" + "，".join(details) + "）"
        lines.append(line)
    if index == 0:
        return f"「{alias}」有歧义，但术语表里没有可用的结构化目标。"
    lines.append("请结合上下文确认具体指哪一个；如果无法确认，应回答“未知/有歧义”。")
    return "\n".join(lines)


def make_messages(user: str, assistant: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": GLOSSARY_SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def choose(prompt: str, options: list[str]) -> str:
    return options[int(stable_hash(prompt)[:8], 16) % len(options)]


def split_for(key: str) -> str:
    value = int(stable_hash("gtnh-glossary-v1", key)[:8], 16) % 10
    if value == 0:
        return "validation"
    if value == 1:
        return "test"
    return "train"


def trainable_target(target: str, kind: str) -> bool:
    text = clean_cell(target)
    if not text:
        return False
    if text in {"GT", "GT工具", "GT机器", "要素"}:
        return False
    if text.startswith(("Mod:", ":", "指南:")):
        return False
    if " / " in text or "、" in text:
        return False
    if kind in {"version", "study", "achievement"}:
        return False
    if "/" in text and not VERSION_SUFFIX_RE.search(text):
        return False
    return True


def build_sft_rows(
    records: list[dict[str, Any]],
    ambiguous_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_users: set[str] = set()

    def add(
        key: str,
        kind: str,
        user: str,
        assistant: str,
        source: str = "",
        split_key: str = "",
    ) -> None:
        if user in seen_users:
            return
        seen_users.add(user)
        rows.append(
            {
                "id": f"glossary:{kind}:{stable_hash(key, user)[:16]}",
                "kind": kind,
                "source": source or "docs/gtnh-slang-glossary.md",
                "split_key": split_key or key,
                "messages": make_messages(user, assistant),
            }
        )

    # Single-target alias lookups.
    for record in records:
        alias = record.get("alias") or ""
        target = record.get("target") or ""
        alias_type = record.get("alias_type") or ""
        if not alias or not target or record.get("ambiguous"):
            continue
        if alias_type in {"canonical", "voltage_tier"}:
            continue
        if normalize(alias) == normalize(target):
            continue
        if not trainable_target(target, record.get("kind") or ""):
            continue
        if not useful_alias(alias, alias_type):
            continue
        if alias_type == "meme_alias":
            answer = (
                f"「{alias}」是 {target} 的社区梗名/俗称，"
                "正式回答建议使用全称。"
            )
        else:
            answer = identity_answer(record)
        if answer.strip() in {"", "。"}:
            continue
        prompt = choose(
            f"{alias}|{target}|{alias_type}",
            [
                f"GTNH 里「{alias}」是什么？",
                f"GTNH 的 {alias} 指什么？",
                f"{alias} 在 GTNH 里是什么意思？",
            ],
        )
        add(
            f"{alias}|{target}",
            "alias_lookup",
            prompt,
            answer,
            record.get("source") or "",
            split_key=f"target:{target}",
        )

        if alias_type in {
            "abbreviation",
            "machine_abbreviation",
            "nickname",
            "community_nickname",
            "zh_machine_short",
            "zh_item_short",
            "assembly_short",
            "purification_water_short",
            "meme_alias",
        }:
            second = choose(
                f"second|{alias}|{target}",
                [
                    f"GTNH 的 {alias} 全称是什么？",
                    f"GTNH 玩家说的「{alias}」是哪台机器？",
                    f"GTNH 术语 {alias} 怎么解释？",
                ],
            )
            add(
                f"second|{alias}|{target}",
                "alias_lookup_variant",
                second,
                answer,
                record.get("source") or "",
                split_key=f"target:{target}",
            )

    # Reverse lookup per target.
    aliases_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        target = record.get("target") or ""
        if target and useful_alias(record.get("alias") or "", record.get("alias_type") or ""):
            aliases_by_target[target].append(record)
    for target, group in aliases_by_target.items():
        if not trainable_target(target, group[0].get("kind") or ""):
            continue
        allowed_types = {
            "abbreviation",
            "machine_abbreviation",
            "nickname",
            "community_nickname",
            "zh_machine_short",
            "zh_item_short",
            "assembly_short",
            "purification_water_short",
            "meme_alias",
            "mod_zh_short",
        }
        short_group = [
            record
            for record in group
            if record.get("alias_type") in allowed_types
            and len(record.get("alias") or "") <= 12
        ]
        if len(short_group) < 2:
            continue
        names: list[str] = [target]
        for record in sorted(short_group, key=lambda item: (len(item["alias"]), item["alias"])):
            if record["alias"] not in names:
                names.append(record["alias"])
        if len(names) < 2:
            continue
        english = next((item.get("english") for item in group if item.get("english")), "")
        stage = next((item.get("stage") for item in group if item.get("stage")), "")
        answer = f"「{target}」的常见叫法：{'、'.join(names[:12])}。"
        if english and english != target:
            answer += f"英文名：{english}。"
        if stage:
            answer += f"阶段：{stage}。"
        add(
            f"reverse|{target}",
            "reverse_lookup",
            f"「{target}」在 GTNH 社区里有哪些简称、俗称或缩写？",
            answer,
            group[0].get("source") or "",
            split_key=f"target:{target}",
        )

    # Target metadata: English name, stage, abbreviation.
    for target, group in aliases_by_target.items():
        if not trainable_target(target, group[0].get("kind") or ""):
            continue
        english = next((item.get("english") for item in group if item.get("english")), "")
        stage = next((item.get("stage") for item in group if item.get("stage")), "")
        abbreviations = sorted(
            {
                item["abbreviation"]
                for item in group
                if item.get("abbreviation") and ABBR_RE.fullmatch(item["abbreviation"])
            }
        )
        if english and english != target:
            add(
                f"english|{target}",
                "target_metadata",
                f"「{target}」的英文名是什么？",
                f"「{target}」的英文名是 {english}。",
                group[0].get("source") or "",
                split_key=f"target:{target}",
            )
        if stage and is_cjk(str(stage)) or stage in {"ULV", "LV", "MV", "HV", "EV", "IV", "LuV",
                                                     "ZPM", "UV", "UHV", "UEV", "UIV", "UMV",
                                                     "UXV", "MAX"}:
            add(
                f"stage|{target}",
                "target_metadata",
                f"「{target}」是哪个阶段的？",
                f"「{target}」属于 {stage} 阶段。",
                group[0].get("source") or "",
                split_key=f"target:{target}",
            )
        if abbreviations:
            add(
                f"abbr|{target}",
                "target_metadata",
                f"「{target}」的英文缩写是什么？",
                f"「{target}」的常用缩写：{'、'.join(abbreviations)}。",
                group[0].get("source") or "",
                split_key=f"target:{target}",
            )

    # Canonical multiblock descriptions.
    for record in records:
        if record.get("alias_type") != "canonical":
            continue
        target = record.get("target") or ""
        if record.get("kind") != "multiblock" or not trainable_target(target, "multiblock"):
            continue
        english = record.get("english") or ""
        stage = record.get("stage") or ""
        answer = f"「{target}」是 {english or target}"
        if stage:
            answer += f"，{stage} 阶段"
        answer += " 的多方块机器。"
        add(
            f"canonical|{target}",
            "canonical_multiblock",
            f"GTNH 里「{target}」是什么机器？",
            answer,
            record.get("source") or "",
            split_key=f"target:{target}",
        )

    # Ambiguity clarification.
    for row in ambiguous_rows:
        if not (2 <= len(row["possible_targets"]) <= 6):
            continue
        add(
            f"ambiguous|{row['normalized']}",
            "ambiguity_clarification",
            f"GTNH 里「{row['alias']}」到底指什么？",
            ambiguity_answer(row),
            "docs/gtnh-slang-glossary.md",
            split_key=f"alias:{row['normalized']}",
        )

    # Term definitions that have no structured target.
    term_types = {
        "mechanic_term",
        "slang",
        "fault_slang",
        "unit",
        "ambiguous_abbreviation",
        "ambiguous_zh_short",
    }
    for record in records:
        if record.get("target"):
            continue
        alias = record.get("alias") or ""
        description = record.get("description") or ""
        alias_type = record.get("alias_type") or ""
        if alias_type not in term_types or not alias or not description:
            continue
        if alias_type == "unit":
            prompt = f"GTNH 里 {alias} 是什么单位？"
            answer = f"{alias}：{description.rstrip('。')}。"
        elif alias_type == "mechanic_term":
            prompt = f"GTNH 的「{alias}」是什么意思？"
            answer = f"{alias}：{description.rstrip('。')}。"
        elif alias_type == "slang":
            prompt = f"GTNH 黑话「{alias}」是什么意思？"
            answer = f"「{alias}」：{description.rstrip('。')}。"
        elif alias_type == "fault_slang":
            prompt = f"GTNH 里「{alias}」是什么故障？"
            answer = f"「{alias}」：{description.rstrip('。')}。"
        else:
            prompt = f"GTNH 里「{alias}」有歧义吗？"
            answer = f"「{alias}」有歧义：{description.rstrip('。')}。请结合上下文确认。"
        add(
            f"term|{alias}|{alias_type}",
            "term_definition",
            prompt,
            answer,
            record.get("source") or "",
            split_key=f"term:{alias}",
        )

    # Voltage tiers.
    for index, tier in enumerate(VOLTAGE_TIERS):
        add(
            f"voltage|{tier['tier']}",
            "voltage_tier",
            f"GTNH 的 {tier['tier']} 是多少 EU/t？",
            f"{tier['tier']}（{tier['english']}）是 {tier['eu']:,} EU/t，属于第 {index} 级电压。",
            "knowledge/gtnh_localization.jsonl",
            split_key=f"voltage:{tier['tier']}",
        )
        add(
            f"voltage-index|{tier['tier']}",
            "voltage_tier",
            f"{tier['tier']} 是 GTNH 的第几级电压？",
            f"{tier['tier']} 是第 {index} 级电压（0 起算），全称 {tier['english']}，{tier['eu']:,} EU/t。",
            "knowledge/gtnh_localization.jsonl",
            split_key=f"voltage:{tier['tier']}",
        )

    # Purification water tiers.
    water_rows = [
        record
        for record in records
        if record.get("alias_type") == "purification_water_short"
    ]
    for record in water_rows:
        if record.get("ambiguous"):
            continue
        alias = record["alias"]
        target = record.get("target") or ""
        abbreviation = record.get("abbreviation") or ""
        answer = f"{alias} = {target}"
        if abbreviation:
            answer += f"（{abbreviation}）"
        answer += "，属于净化单元系列。"
        add(
            f"water|{alias}",
            "purification_water",
            f"GTNH 的{alias}是什么机器？",
            answer,
            record.get("source") or "",
            split_key=f"target:{target}",
        )

    # Assembly line family.
    for record in records:
        if record.get("alias_type") != "assembly_short":
            continue
        if record.get("ambiguous"):
            continue
        alias = record["alias"]
        target = record.get("target") or ""
        if not trainable_target(target, record.get("kind") or ""):
            continue
        abbreviation = record.get("abbreviation") or ""
        stage = record.get("stage") or ""
        note = record.get("description") or ""
        answer = f"「{alias}」= {target}"
        if abbreviation:
            answer += f"（{abbreviation}）"
        if stage:
            answer += f"，{stage} 阶段"
        answer += "。"
        if note:
            answer += note.rstrip("。") + "。"
        add(
            f"assembly|{alias}",
            "assembly_family",
            f"GTNH 的「{alias}」是哪条装配线？",
            answer,
            record.get("source") or "",
            split_key=f"target:{target}",
        )

    return rows


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "alias",
        "alias_type",
        "language",
        "target",
        "english",
        "abbreviation",
        "stage",
        "kind",
        "ambiguous",
        "source",
        "url",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_readme(path: Path, counts: dict[str, int]) -> None:
    text = f"""# GTNH Glossary Dataset v1

由 `scripts/export_gtnh_glossary_dataset.py` 生成，用于 GTNH 术语、俗称、缩写
和实体别名检索/SFT 训练。数据来源见 `manifest.json`。

## 文件

- `aliases.jsonl`：每条 alias → target 的扁平记录，包含类型、缩写、阶段、歧义标记。
- `targets.jsonl`：按目标聚合的别名表。
- `ambiguous.jsonl`：一个别名对应多个目标的歧义表。
- `all.jsonl`：全部 SFT 样本（train + validation + test）。
- `train.jsonl` / `validation.jsonl` / `test.jsonl`：按目标稳定切分的 SFT 样本。
- `glossary.csv`：便于人工查看的扁平表。
- `manifest.json`：来源、数量、切分策略和输出哈希。

## 数量

- alias 记录：{counts['alias_records']}
- 目标：{counts['targets']}
- 歧义别名：{counts['ambiguous_aliases']}
- SFT 样本：{counts['sft_rows']}（train {counts['train']} / validation {counts['validation']} / test {counts['test']}）

## SFT 格式

每行是 chat 格式：

```json
{{"id": "...", "kind": "alias_lookup", "source": "...", "messages": [
  {{"role": "system", "content": "..."}},
  {{"role": "user", "content": "GTNH 里「进装」是什么？"}},
  {{"role": "assistant", "content": "「进装」是 进阶装配线（Advanced Assembly Line，缩写 AAL，LuV 阶段，多方块机器）。"}}
]}}
```

## 切分

按 `split_key`（目标键、术语键或电压等级键）的 SHA-256 取模 10：
0 → validation，1 → test，其余 → train。同一目标的所有样本共享目标键，
避免同一实体跨 split 泄漏。

## 注意

- 别名来自 Wiki 和社区俗称，包含少量梗名、错拼和串台；`ambiguous.jsonl`
  与记录中的 `ambiguous` 字段用于保留不确定性，不应全部当作唯一事实。
- 当前数据是 GTNH 2.9.x 的术语表，不包含配方、结构数量或实时库存。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/gtnh_glossary_v1",
        help="Output directory.",
    )
    args = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)

    by_title, by_base, by_english = load_entities()
    records = merge_records(
        doc_records(by_title, by_base, by_english)
        + wiki_alias_records(by_title, by_base, by_english)
        + entity_alias_records(by_title, by_base, by_english)
        + common_alias_records(by_title, by_base, by_english)
        + voltage_records()
    )
    records, ambiguous_rows = mark_ambiguity(records)

    records.sort(
        key=lambda row: (
            normalize(row.get("alias") or ""),
            normalize(row.get("target_base") or ""),
            row.get("alias_type") or "",
        )
    )
    for record in records:
        record["id"] = "alias:" + stable_hash(
            record.get("alias") or "",
            record.get("target_base") or "",
            record.get("alias_type") or "",
        )[:16]

    # Target aggregates.
    targets: dict[str, dict[str, Any]] = {}
    for record in records:
        target = record.get("target") or ""
        if not target:
            continue
        bucket = targets.setdefault(
            target,
            {
                "target": target,
                "target_base": record.get("target_base") or target,
                "english": record.get("english") or "",
                "kind": record.get("kind") or "",
                "stage": record.get("stage") or "",
                "aliases": [],
                "abbreviations": [],
            },
        )
        if record["alias"] not in bucket["aliases"]:
            bucket["aliases"].append(record["alias"])
        if record.get("abbreviation") and record["abbreviation"] not in bucket["abbreviations"]:
            bucket["abbreviations"].append(record["abbreviation"])
        for field in ("english", "kind", "stage"):
            if not bucket.get(field) and record.get(field):
                bucket[field] = record[field]
    target_rows = sorted(targets.values(), key=lambda row: normalize(row["target"]))
    for row in target_rows:
        row["aliases"].sort(key=lambda item: (len(item), item))
        row["abbreviations"].sort()

    sft_rows = build_sft_rows(records, ambiguous_rows)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for row in sft_rows:
        split = split_for(str(row.get("split_key") or row["id"]))
        splits[split].append(row)
    for split_rows in splits.values():
        split_rows.sort(key=lambda row: row["id"])
    all_rows = sorted(sft_rows, key=lambda row: row["id"])

    write_jsonl(output / "aliases.jsonl", records)
    write_jsonl(output / "targets.jsonl", target_rows)
    write_jsonl(output / "ambiguous.jsonl", ambiguous_rows)
    write_jsonl(output / "all.jsonl", all_rows)
    for split, split_rows in splits.items():
        write_jsonl(output / f"{split}.jsonl", split_rows)
    write_csv(output / "glossary.csv", records)

    counts = {
        "alias_records": len(records),
        "targets": len(target_rows),
        "ambiguous_aliases": len(ambiguous_rows),
        "sft_rows": len(sft_rows),
        "all": len(all_rows),
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "test": len(splits["test"]),
    }
    write_readme(output / "README.md", counts)

    manifest = {
        "schema": "gtnh_glossary_dataset.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "GTNH 2.9.x",
        "sources": [
            "knowledge/gtnh_wiki_entities.jsonl",
            "knowledge/gtnh_wiki_aliases.jsonl",
            "knowledge/gtnh_common_aliases.jsonl",
            "knowledge/gtnh_localization.jsonl",
            "docs/gtnh-slang-glossary.md",
        ],
        "counts": counts,
        "alias_type_counts": dict(Counter(row.get("alias_type") or "" for row in records).most_common()),
        "kind_counts": dict(Counter(row.get("kind") or "" for row in records).most_common()),
        "split_policy": (
            "stable sha256 of split_key modulo 10: 0 -> validation, "
            "1 -> test, otherwise train; samples for the same target share "
            "the same split_key"
        ),
        "outputs": {
            name: {
                "sha256": file_sha256(output / name),
                "bytes": (output / name).stat().st_size,
            }
            for name in (
                "aliases.jsonl",
                "targets.jsonl",
                "ambiguous.jsonl",
                "all.jsonl",
                "train.jsonl",
                "validation.jsonl",
                "test.jsonl",
                "glossary.csv",
                "README.md",
            )
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print("output:", output)


if __name__ == "__main__":
    main()

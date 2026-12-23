"""Extract structured GTNH Wiki entities, aliases, and multiblock blocks.

The source JSONL files are produced by ``build_wiki_snapshot.py``.  This
script performs a second, deterministic extraction pass over the cached
wikitext so the bot can query compact records instead of scanning the full
snapshot for every question.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

SOURCE_LICENSES = {
    "en": "CC BY-SA 4.0 unless otherwise noted",
    "zh": (
        "Mixed: Chinese-original content CC BY-NC-SA 3.0; "
        "English-derived content CC BY-SA 3.0; "
        "MCMOD-derived content CC BY-NC-SA 3.0"
    ),
}

TEMPLATE_KINDS = {
    "条目/可获得对象": "item",
    "条目/材料": "material",
    "条目/多方块结构": "multiblock",
    "条目/实体": "entity",
    "条目/维度": "dimension",
    "条目/任务章节": "quest",
    "条目/研究章节": "study",
    "条目/成就章节": "achievement",
    "Infobox Multiblock": "multiblock",
    "Infobox Item": "item",
    "Infobox Mod": "mod",
    "Infobox version": "version",
}

NICKNAME_FIELDS = ("属性-俗称", "属性-别名", "俗称", "别名")
ABBREVIATION_FIELDS = ("属性-英文缩写", "英文缩写", "缩写")
ENGLISH_NAME_FIELDS = ("属性-英文名", "英文名")

STRUCTURED_FIELD_PREFIXES = (
    "属性-",
    "索引-",
    "信息-尺寸",
    "信息-主机型",
    "信息-允许投影仪",
    "结构-主机位置",
    "控制-合成表类型",
    "控制-第二合成表类型",
    "控制-电压族",
)

ENGLISH_FIELD_NAMES = {
    "name",
    "type",
    "tier",
    "size",
    "source",
    "energyHatches",
    "overclocks",
    "pollution",
    "mod",
    "version",
}

_VERSION_SUFFIX = re.compile(r"/\d+\.\d+(?:\.\d+)*(?:-[A-Za-z0-9.]+)?$")
_ALIAS_SPLIT = re.compile(r"[,，、;；]+")
_WIKI_LINK_TARGET = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_FILE_LINK = re.compile(r"\[\[(?:File|Image|文件|图片):[^\]]*\]\]", re.I)
_EXTERNAL_LINK = re.compile(r"\[(https?://\S+)\s+([^\]]+)\]")
_COLOR_TEMPLATE = re.compile(
    r"\{\{\s*Color\s*\|[^|{}]*\|([^{}]*)\}\}",
    re.I,
)
_ITEM_TEMPLATE = re.compile(r"\{\{\s*[Ii]tem\s*\|([^{}\n]+)\}\}")
_TAG = re.compile(r"<[^>]+>")
_REF = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.S | re.I)
_SPACE = re.compile(r"\s+")
_REDIRECT = re.compile(
    r"^\s*#(?:redirect|重定向)\s*:?\s*\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]",
    re.I,
)


@dataclass
class EntityRecord:
    entity_id: str
    language: str
    title: str
    base_title: str
    kind: str
    template: str
    url: str
    updated: str
    source_snapshot: str
    fields: dict[str, str] = field(default_factory=dict)
    aliases: list[dict[str, str]] = field(default_factory=list)
    components: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        english_name = (
            _first_field(self.fields, ENGLISH_NAME_FIELDS)
            or _english_wiki_title(self.fields.get("属性-英文维基", ""))
            or (self.fields.get("name", "") if self.language == "en" else "")
        )
        version = _first_field(
            self.fields,
            ("索引-内容版本", "索引-数据版本", "属性-内容版本", "version"),
        )
        stage = _first_field(
            self.fields,
            ("属性-出现阶段", "属性-使用阶段", "属性-等级", "tier"),
        )
        aliases = sorted(
            {
                item["alias"]
                for item in self.aliases
                if item.get("alias")
            },
            key=lambda value: (value.casefold(), value),
        )
        minimum = None
        maximum: int | None = None
        has_unbounded = False
        if self.components:
            minimum = sum(
                int(item["minimum"])
                for item in self.components
                if item.get("minimum") is not None
            )
            if any(item.get("maximum") is None for item in self.components):
                has_unbounded = True
            else:
                maximum = sum(
                    int(item["maximum"])
                    for item in self.components
                    if item.get("maximum") is not None
                )
        return {
            "entity_id": self.entity_id,
            "language": self.language,
            "title": self.title,
            "base_title": self.base_title,
            "kind": self.kind,
            "template": self.template,
            "english_name": english_name,
            "aliases": aliases,
            "version": version,
            "stage": stage,
            "size": self.fields.get("信息-尺寸") or self.fields.get("size"),
            "controller_position": self.fields.get("结构-主机位置"),
            "block_type_count": len(self.components),
            "minimum_total_blocks": minimum,
            "maximum_finite_total_blocks": maximum,
            "has_unbounded_block_quantities": has_unbounded,
            "aggregate_scope": (
                "sum of all listed component rows; pages may list alternative "
                "tiers or optional modules, so prefer per-component quantities"
                if self.components
                else ""
            ),
            "components": self.components,
            "fields": self.fields,
            "url": self.url,
            "updated": self.updated,
            "source_snapshot": self.source_snapshot,
        }


def _normalize_alias(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _strip_markup(value: str) -> str:
    value = _REF.sub("", value)
    value = _FILE_LINK.sub("", value)
    value = _COLOR_TEMPLATE.sub(lambda match: match.group(1), value)
    value = _EXTERNAL_LINK.sub(lambda match: match.group(2), value)
    value = _WIKI_LINK_TARGET.sub(lambda match: match.group(1), value)
    value = re.sub(r"\{\{[^{}]*\}\}", " ", value)
    value = value.replace("'''", "").replace("''", "")
    value = value.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    value = _TAG.sub(" ", value)
    value = value.replace("&nbsp;", " ")
    return _SPACE.sub(" ", value).strip()


def _first_field(fields: dict[str, str], names: Iterable[str]) -> str:
    for name in names:
        value = fields.get(name, "").strip()
        if value:
            return value
    return ""


def _english_wiki_title(value: str) -> str:
    match = re.search(r"\[https?://\S+\s+([^\]]+)\]", value)
    return _strip_markup(match.group(1)) if match else ""


def _detect_language(path: Path) -> str:
    name = path.name.casefold()
    return "zh" if "zh" in name or "huiji" in name else "en"


def _find_primary_template(text: str) -> tuple[str, int] | None:
    best: tuple[str, int] | None = None
    for template in TEMPLATE_KINDS:
        match = re.search(
            r"\{\{\s*" + re.escape(template) + r"(?=\s*[\|}])",
            text,
        )
        if match and (best is None or match.start() < best[1]):
            best = (template, match.start())
    return best


def _extract_line_fields(
    text: str,
    names: set[str] | None = None,
    prefixes: tuple[str, ...] = (),
) -> dict[str, str]:
    """Extract top-level-looking template parameters using line boundaries."""

    lines = text.splitlines()
    fields: dict[str, str] = {}
    index = 0
    while index < len(lines):
        match = re.match(r"^\|([^=\n]+)=(.*)$", lines[index])
        index += 1
        if not match:
            continue
        key = match.group(1).strip()
        if names is not None and key not in names:
            if not any(key.startswith(prefix) for prefix in prefixes):
                continue
        if key in fields:
            continue
        value_lines = [match.group(2).strip()]
        while index < len(lines):
            candidate = lines[index]
            if candidate.startswith("|") or candidate.strip() == "}}":
                break
            if candidate.startswith("[[Category:") or candidate.startswith("[[分类:"):
                break
            if not value_lines[0] and candidate.strip():
                value_lines = [candidate.strip()]
            elif candidate.strip():
                value_lines.append(candidate.strip())
            index += 1
        fields[key] = "\n".join(value_lines).strip()
    return fields


def _alias_values(value: str) -> list[str]:
    cleaned = _strip_markup(value)
    if not cleaned or len(cleaned) > 120:
        return []
    results: list[str] = []
    for part in _ALIAS_SPLIT.split(cleaned):
        alias = part.strip(" \t\"'“”‘’（）()[]")
        alias = re.sub(r"^(?:简称|俗称|别名)\s*[:：]\s*", "", alias)
        if not alias or alias in {"—", "-", "N/A", "暂无"}:
            continue
        if alias.casefold() in {"none", "null", "无"}:
            continue
        results.append(alias)
    return results


def _make_aliases(entity: EntityRecord) -> list[dict[str, str]]:
    aliases: list[dict[str, str]] = []

    def add(alias: str, alias_type: str, source_field: str) -> None:
        alias = alias.strip()
        if not alias:
            return
        aliases.append(
            {
                "alias": alias,
                "normalized": _normalize_alias(alias),
                "alias_type": alias_type,
                "source_field": source_field,
            }
        )

    add(entity.title, "canonical", "title")
    if entity.base_title != entity.title:
        add(entity.base_title, "canonical_versionless", "title")
    for field_name in NICKNAME_FIELDS:
        for value in _alias_values(entity.fields.get(field_name, "")):
            add(value, "nickname", field_name)
    for field_name in ABBREVIATION_FIELDS:
        for value in _alias_values(entity.fields.get(field_name, "")):
            add(value, "abbreviation", field_name)
    for field_name in ENGLISH_NAME_FIELDS:
        for value in _alias_values(entity.fields.get(field_name, "")):
            add(value, "english_name", field_name)
    english_wiki_title = _english_wiki_title(
        entity.fields.get("属性-英文维基", "")
    )
    if english_wiki_title:
        add(english_wiki_title, "english_wiki_title", "属性-英文维基")

    # English multiblock intros commonly use "Full Name (ACRONYM)".
    if entity.language == "en" and entity.kind == "multiblock":
        bold = re.search(r"'''([^'\n]{2,100})'''", entity.fields.get("_intro", ""))
        if bold:
            add(_strip_markup(bold.group(1)), "intro_bold", "_intro")
            acronym = re.search(
                r"'''" + re.escape(bold.group(1)) + r"'''\s*\(([A-Z][A-Z0-9-]{1,12})\)",
                entity.fields.get("_intro", ""),
            )
            if acronym:
                add(acronym.group(1), "abbreviation", "_intro")

    deduplicated: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in aliases:
        key = (item["normalized"], item["alias_type"], item["source_field"])
        if item["normalized"] and key not in seen:
            seen.add(key)
            deduplicated.append(item)
    return deduplicated


def _item_names(raw: str) -> list[str]:
    names: list[str] = []
    for match in _ITEM_TEMPLATE.finditer(raw):
        values = [part.strip() for part in match.group(1).split("|")]
        if not values:
            continue
        name = values[0].strip()
        if not name or "=" in name:
            continue
        name = _strip_markup(name)
        if name:
            names.append(name)
    return list(dict.fromkeys(names))


def _parse_quantity(remainder: str) -> tuple[int | None, int | None, bool, str]:
    value = _strip_markup(remainder)
    match = re.search(
        r"(?:^|[,，]\s*)(?:合计\s*)?"
        r"(\d[\d,]*)(?:\s*([-–—~～至])\s*(\d[\d,]*))?(\+)?",
        value,
    )
    if match:
        minimum = int(match.group(1).replace(",", ""))
        maximum = (
            int(match.group(3).replace(",", ""))
            if match.group(3)
            else minimum
        )
        unbounded = bool(match.group(4))
        quantity = match.group(0).strip(" ,，")
        if unbounded:
            maximum = None
        note = value[match.end() :].strip(" ，,;；")
        return minimum, maximum, unbounded, quantity + "\0" + note

    at_least = re.search(r"至少\s*(\d[\d,]*)", value)
    if at_least:
        count = int(at_least.group(1).replace(",", ""))
        note = value[at_least.end() :].strip(" ，,;；")
        return count, None, True, at_least.group(0) + "\0" + note

    optional = re.search(r"可不装|可不放|可选", value)
    if optional:
        note = value[optional.end() :].strip(" ，,;；")
        return 0, None, True, optional.group(0) + "\0" + note

    per_layer = re.search(r"(?:每层|每片)\s*(?:各)?\s*[一1]\s*(?:个|块)?", value)
    if per_layer:
        note = value[per_layer.end() :].strip(" ，,;；")
        return 1, None, True, per_layer.group(0) + "\0" + note

    labeled = list(
        re.finditer(
            r"(?:T\d+(?:\s*/\s*T\d+)?|基础|升级|阶段)\s*[:：]\s*"
            r"(\d[\d,]*(?:\s*[-–—~～至]\s*\d[\d,]*)?)",
            value,
            re.I,
        )
    )
    if labeled:
        bounds: list[tuple[int, int]] = []
        for match in labeled:
            numbers = re.findall(r"\d[\d,]*", match.group(1))
            first = int(numbers[0].replace(",", ""))
            second = int(numbers[-1].replace(",", ""))
            bounds.append((min(first, second), max(first, second)))
        minimum = min(item[0] for item in bounds)
        maximum = max(item[1] for item in bounds)
        quantity = value[labeled[0].start() : labeled[-1].end()].strip(" ，,;；")
        return minimum, maximum, False, quantity + "\0" + value[labeled[-1].end() :].strip(
            " ，,;；"
        )

    return None, None, False, value


def _parse_chinese_component(field_name: str, raw: str) -> dict[str, Any]:
    item_names = _item_names(raw)
    first_item_end = 0
    item_match = _ITEM_TEMPLATE.search(raw)
    if item_match:
        first_item_end = item_match.end()
    remainder = raw[first_item_end:] if first_item_end else raw
    minimum, maximum, unbounded, quantity_and_note = _parse_quantity(remainder)
    quantity_text, _, note = quantity_and_note.partition("\0")
    display_name = "或".join(item_names) if item_names else _strip_markup(raw)
    return {
        "field": field_name,
        "name": display_name,
        "item_names": item_names,
        "quantity_raw": quantity_text,
        "minimum": minimum,
        "maximum": maximum,
        "unbounded": unbounded,
        "note": note,
        "functional": bool(
            re.search(
                r"(?:总线|仓|接口|链接|hatch|bus)",
                display_name,
                re.I,
            )
        ),
        "raw": raw.strip(),
    }


def _parse_english_structure(text: str) -> list[dict[str, Any]]:
    match = re.search(
        r"={2,}\s*Construction\s*={2,}\s*(.*?)(?=\n={2,}[^=\n]|\Z)",
        text,
        re.S | re.I,
    )
    if not match:
        match = re.search(
            r"'''Structure'''\s*(.*?)(?=\n\s*'''Wallsharing'''|\n==|$)",
            text,
            re.S | re.I,
        )
        if not match:
            return []
    section = re.split(
        r"\n\s*'''Wallsharing'''",
        match.group(1),
        maxsplit=1,
        flags=re.I,
    )[0]
    components: list[dict[str, Any]] = []
    for index, line in enumerate(section.splitlines(), start=1):
        value = line.strip()
        if not value.startswith("*"):
            continue
        value = value.lstrip("*").strip()
        if not value:
            continue
        controller = value.casefold().startswith("controller")
        quantity_match = re.match(
            r"(\d[\d,]*)(?:\s*([-–—~～至])\s*(\d[\d,]*))?(\+)?\s+(.+)",
            value,
        )
        if controller:
            display_name = value
            minimum = maximum = 1
            unbounded = False
            quantity_raw = "1"
            note = _strip_markup(value)
        elif quantity_match:
            minimum = int(quantity_match.group(1).replace(",", ""))
            maximum = (
                int(quantity_match.group(3).replace(",", ""))
                if quantity_match.group(3)
                else minimum
            )
            unbounded = bool(quantity_match.group(4))
            if unbounded:
                maximum = None
            display_name = quantity_match.group(5).strip()
            note = _strip_markup(value)
            quantity_raw = quantity_match.group(0)[: -len(quantity_match.group(5))].strip()
        else:
            continue
        display_name = _strip_markup(
            re.split(r"\s*:\s*", display_name, maxsplit=1)[0].strip()
        )
        components.append(
            {
                "field": f"structure-{index}",
                "name": display_name,
                "item_names": [display_name],
                "quantity_raw": quantity_raw,
                "minimum": minimum,
                "maximum": maximum,
                "unbounded": unbounded,
                "note": note,
                "functional": bool(
                    re.search(
                        r"(?:hatch|bus|controller)",
                        display_name,
                        re.I,
                    )
                ),
                "raw": value,
            }
        )
    return components


def _record_from_page(
    page: dict[str, Any],
    language: str,
    snapshot: Path,
) -> EntityRecord | None:
    title = str(page.get("title") or "").strip()
    text = str(page.get("wikitext") or "")
    primary = _find_primary_template(text)
    if not title or not primary:
        return None
    template, start = primary
    kind = TEMPLATE_KINDS[template]
    base_title = _VERSION_SUFFIX.sub("", title)
    page_url = str(page.get("url") or "")
    updated = str(page.get("updated") or "")
    source_name = snapshot.as_posix()
    entity_id = "wiki:" + hashlib.sha256(
        f"{language}\0{title}".encode("utf-8")
    ).hexdigest()[:20]

    field_names = set(NICKNAME_FIELDS)
    field_names.update(ABBREVIATION_FIELDS)
    field_names.update(ENGLISH_NAME_FIELDS)
    field_names.update(
        {
            "信息-尺寸",
            "信息-主机型",
            "信息-允许投影仪",
            "结构-主机位置",
            "控制-合成表类型",
            "控制-第二合成表类型",
            "控制-电压族",
        }
    )
    field_names.update(ENGLISH_FIELD_NAMES if language == "en" else ())
    fields = _extract_line_fields(
        text[start:],
        names=field_names,
        prefixes=STRUCTURED_FIELD_PREFIXES,
    )

    if kind == "multiblock":
        if language == "en":
            intro = text[start : start + 2500]
            fields["_intro"] = intro
            components = _parse_english_structure(text)
        else:
            structure_fields = [
                (key, value)
                for key, value in _extract_line_fields(
                    text[start:],
                    names=None,
                    prefixes=("信息-结构数据-",),
                ).items()
                if key.startswith("信息-结构数据-")
            ]
            structure_fields.sort(
                key=lambda item: int(item[0].rsplit("-", 1)[-1])
                if item[0].rsplit("-", 1)[-1].isdigit()
                else 9999
            )
            components = [
                _parse_chinese_component(key, value)
                for key, value in structure_fields
            ]
    else:
        components = []

    entity = EntityRecord(
        entity_id=entity_id,
        language=language,
        title=title,
        base_title=base_title,
        kind=kind,
        template=template,
        url=page_url,
        updated=updated,
        source_snapshot=source_name,
        fields=fields,
        components=components,
    )
    entity.aliases = _make_aliases(entity)
    return entity


def _redirect_aliases(
    pages: list[dict[str, Any]],
    language: str,
    snapshot: Path,
) -> list[dict[str, Any]]:
    aliases: list[dict[str, Any]] = []
    for page in pages:
        title = str(page.get("title") or "").strip()
        match = _REDIRECT.match(str(page.get("wikitext") or ""))
        if not title or not match:
            continue
        target = _strip_markup(match.group(1))
        aliases.append(
            {
                "alias": title,
                "normalized": _normalize_alias(title),
                "alias_type": "redirect",
                "source_field": "redirect",
                "target_title": target,
                "language": language,
                "entity_id": "",
                "target_base_title": target,
                "url": str(page.get("url") or ""),
                "source_snapshot": snapshot.as_posix(),
                "updated": str(page.get("updated") or ""),
            }
        )
    return aliases


def _load_pages(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_catalog(paths: Iterable[Path]) -> tuple[
    list[EntityRecord],
    list[dict[str, Any]],
    dict[str, Any],
]:
    entities: list[EntityRecord] = []
    alias_rows: list[dict[str, Any]] = []
    raw_page_count = 0
    source_rows: list[dict[str, Any]] = []
    for path in paths:
        pages = _load_pages(path)
        language = _detect_language(path)
        raw_page_count += len(pages)
        source_rows.append(
            {
                "path": path.as_posix(),
                "language": language,
                "pages": len(pages),
            }
        )
        for page in pages:
            entity = _record_from_page(page, language, path)
            if entity is None:
                continue
            entities.append(entity)
            for alias in entity.aliases:
                alias_rows.append(
                    {
                        **alias,
                        "target_title": entity.title,
                        "target_base_title": entity.base_title,
                        "language": entity.language,
                        "entity_id": entity.entity_id,
                        "url": entity.url,
                        "source_snapshot": entity.source_snapshot,
                        "updated": entity.updated,
                    }
                )
        alias_rows.extend(_redirect_aliases(pages, language, path))

    # Mark an alias as ambiguous only when its non-redirect spelling reaches
    # more than one structured entity.
    targets_by_alias: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in alias_rows:
        if row.get("entity_id") and row.get("alias_type") != "redirect":
            target = row.get("target_base_title") or row["target_title"]
            targets_by_alias[(row["language"], row["normalized"])].add(target)
    for row in alias_rows:
        if row.get("entity_id"):
            row["ambiguous"] = (
                len(targets_by_alias[(row["language"], row["normalized"])]) > 1
            )
        else:
            row["ambiguous"] = False

    counts = Counter(entity.kind for entity in entities)
    multiblocks = [entity for entity in entities if entity.kind == "multiblock"]
    unique_alias_keys = {
        (row["language"], row["normalized"]) for row in alias_rows
    }
    ambiguous_keys = {
        key for key, targets in targets_by_alias.items() if len(targets) > 1
    }
    summary = {
        "raw_pages": raw_page_count,
        "structured_entities": len(entities),
        "entity_kinds": dict(sorted(counts.items())),
        "multiblocks": len(multiblocks),
        "multiblocks_with_block_data": sum(
            bool(entity.components) for entity in multiblocks
        ),
        "block_component_records": sum(
            len(entity.components) for entity in multiblocks
        ),
        "alias_records": len(alias_rows),
        "unique_alias_normalized": len(unique_alias_keys),
        "ambiguous_alias_normalized": len(ambiguous_keys),
        "sources": source_rows,
        "licenses": SOURCE_LICENSES,
    }
    return entities, alias_rows, summary


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    entities: list[EntityRecord],
    alias_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    entity_rows = [entity.summary() for entity in entities]
    multiblock_rows = [
        entity.summary() for entity in entities if entity.kind == "multiblock"
    ]
    paths = {
        "entities": output_dir / "gtnh_wiki_entities.jsonl",
        "multiblocks": output_dir / "gtnh_wiki_multiblocks.jsonl",
        "aliases": output_dir / "gtnh_wiki_aliases.jsonl",
        "multiblocks_csv": output_dir / "gtnh_wiki_multiblocks.csv",
        "aliases_csv": output_dir / "gtnh_wiki_aliases.csv",
        "manifest": output_dir / "gtnh_wiki_catalog_manifest.json",
    }
    _write_jsonl(paths["entities"], entity_rows)
    _write_jsonl(paths["multiblocks"], multiblock_rows)
    _write_jsonl(
        paths["aliases"],
        sorted(
            alias_rows,
            key=lambda row: (
                row["language"],
                row["normalized"],
                row["target_title"],
                row["alias_type"],
                row["alias"],
            ),
        ),
    )
    _write_csv(
        paths["multiblocks_csv"],
        [
            {
                **row,
                "aliases": " | ".join(row["aliases"]),
            }
            for row in multiblock_rows
        ],
        [
            "entity_id",
            "language",
            "title",
            "base_title",
            "english_name",
            "aliases",
            "version",
            "stage",
            "size",
            "controller_position",
            "block_type_count",
            "minimum_total_blocks",
            "maximum_finite_total_blocks",
            "has_unbounded_block_quantities",
            "aggregate_scope",
            "url",
            "updated",
        ],
    )
    _write_csv(
        paths["aliases_csv"],
        alias_rows,
        [
            "alias",
            "normalized",
            "alias_type",
            "source_field",
            "target_title",
            "language",
            "ambiguous",
            "entity_id",
            "url",
            "updated",
            "source_snapshot",
        ],
    )

    manifest = {
        "schema": "gtnh_wiki_catalog.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **summary,
        "outputs": {},
    }
    for name, path in paths.items():
        if name == "manifest" or not path.exists():
            continue
        manifest["outputs"][name] = {
            "path": path.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshots",
        type=Path,
        nargs="+",
        default=[
            ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
            ROOT / "knowledge" / "wiki_snapshot.jsonl",
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "knowledge",
    )
    args = parser.parse_args()

    paths = list(dict.fromkeys(path.resolve() for path in args.snapshots))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("missing snapshot(s): " + ", ".join(missing))
    entities, aliases, summary = build_catalog(paths)
    manifest = write_outputs(entities, aliases, summary, args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

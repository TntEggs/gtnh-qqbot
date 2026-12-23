"""Normalize live AE data and turn stock levels into deterministic advice."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.integrations.ae_inventory import FetchedAEState

_FORMATTING_CODE = re.compile(r"\u00a7.")
_WHITESPACE = re.compile(r"\s+")
_ALLOWED_KINDS = {"auto", "item", "fluid"}
_ALLOWED_UNITS = {"auto", "item", "mB"}
_ENTITY_SUFFIXES = tuple(
    sorted(
        {
            "等离子体",
            "流体管道",
            "机械方块",
            "线圈方块",
            "覆盖板",
            "薄板金属",
            "燃烧室",
            "矿石",
            "蜂窝",
            "螺丝",
            "螺栓",
            "框架",
            "管道",
            "齿轮",
            "转子",
            "锭",
            "粉",
            "粒",
            "板",
            "箔",
            "块",
            "杆",
            "环",
            "线",
            "币",
        },
        key=len,
        reverse=True,
    )
)
_GENERIC_ENTITY_TERMS = {
    "当前",
    "库存",
    "仓库",
    "存储",
    "家里",
    "基地",
    "东西",
    "材料",
    "物品",
    "数量",
    "多少",
    "还有",
    "剩余",
    "剩下",
    "一个",
    "一组",
    "几个",
    "几组",
}


@dataclass(frozen=True)
class StockRecord:
    key: str
    kind: str
    source_id: int | None
    name: str
    label: str
    zh_label: str
    display_name: str
    damage: int
    amount: int
    unit: str
    max_stack: int | None
    is_craftable: bool
    craftable_key: str
    mapped_item_key: str
    ore_names: tuple[str, ...]
    aliases: tuple[str, ...] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "id": self.source_id,
            "name": self.name,
            "damage": self.damage,
            "label": self.label,
            "zh_label": self.zh_label,
            "display_name": self.display_name,
            "amount": self.amount,
            "unit": self.unit,
            "max_stack": self.max_stack,
            "is_craftable": self.is_craftable,
            "craftable_key": self.craftable_key,
            "mapped_item_key": self.mapped_item_key,
            "ore_names": list(self.ore_names),
        }


@dataclass(frozen=True)
class CpuRecord:
    id: str
    name: str
    busy: bool
    status: str
    cpu_index: int | None
    storage: int | None
    co_processors: int | None
    output: str
    active_stacks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "busy": self.busy,
            "status": self.status,
            "cpu_index": self.cpu_index,
            "storage": self.storage,
            "co_processors": self.co_processors,
            "output": self.output,
            "active_stacks": self.active_stacks,
        }


@dataclass(frozen=True)
class InventorySnapshot:
    items: tuple[StockRecord, ...]
    fluids: tuple[StockRecord, ...]
    craftables: tuple[StockRecord, ...]
    cpus: tuple[CpuRecord, ...]
    guest: bool
    read_only: bool
    fetched_at: str
    source_url: str
    cache_age_seconds: float
    from_cache: bool

    def fluid_by_name(self, name: str) -> StockRecord:
        folded = _normalize_text(name)
        for fluid in self.fluids:
            if _normalize_text(fluid.name) == folded:
                return fluid
        raise KeyError(name)

    def capacity(self) -> dict[str, Any]:
        total = len(self.cpus)
        busy = sum(cpu.busy for cpu in self.cpus)
        return {
            "total": total,
            "busy": busy,
            "free": total - busy,
            "busy_cpus": [cpu.to_dict() for cpu in self.cpus if cpu.busy],
        }

    def summary_dict(self) -> dict[str, Any]:
        return {
            "counts": {
                "items": len(self.items),
                "fluids": len(self.fluids),
                "craftable_samples": len(self.craftables),
                "cpus": len(self.cpus),
            },
            "crafting_capacity": self.capacity(),
        }


@dataclass(frozen=True)
class _Resolution:
    status: str
    matches: tuple[StockRecord, ...] = ()
    catalog_matches: tuple[StockRecord, ...] = ()
    ambiguous: tuple[StockRecord, ...] = ()
    score: int = 0


def _normalize_text(value: object) -> str:
    text = _FORMATTING_CODE.sub("", str(value or ""))
    return _WHITESPACE.sub(" ", text).strip().casefold()


def _compact_text(value: object) -> str:
    return re.sub(r"[\s\-_:./]+", "", _normalize_text(value))


def _clean_label(value: object) -> str:
    return _WHITESPACE.sub(" ", _FORMATTING_CODE.sub("", str(value or ""))).strip()


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _ore_names(value: object) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(str(item) for item in value if str(item))
    if isinstance(value, dict):
        return tuple(str(item) for item in value.keys() if str(item))
    return ()


def _amount(raw: Mapping[str, Any], kind: str) -> int:
    if kind == "fluid":
        keys = ("amount", "size", "count", "quantity")
    else:
        keys = ("size", "count", "quantity", "amount")
    for key in keys:
        if key in raw and raw[key] is not None:
            return max(0, _as_int(raw[key]))
    return 0


def _normalize_records(
    records: Iterable[Mapping[str, Any]],
    *,
    kind: str,
    catalog: bool = False,
) -> tuple[StockRecord, ...]:
    aggregated: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    unit = "mB" if kind == "fluid" else "item"

    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name", "")).strip()
        label = _clean_label(raw.get("label", ""))
        zh_label = _clean_label(raw.get("zhLabel", ""))
        display_name = zh_label or label or name
        damage = _as_int(raw.get("damage", 0))
        mapped_item_key = str(raw.get("mappedItemKey", "")).strip()
        base_key = mapped_item_key or f"{name}:{damage}"
        key = f"{kind}:{base_key}|{_normalize_text(label)}"
        amount = 0 if catalog else _amount(raw, kind)
        is_craftable = catalog or bool(raw.get("isCraftable", False))
        ore_names = _ore_names(raw.get("oreNames", []))
        aliases = (
            zh_label,
            label,
            name,
            mapped_item_key,
            str(raw.get("craftableKey", "")),
            str(raw.get("pinyin", "")),
            str(raw.get("pinyinCompact", "")),
            str(raw.get("pinyinInitials", "")),
            *ore_names,
        )

        if key not in aggregated:
            order.append(key)
            aggregated[key] = {
                "key": key,
                "kind": kind,
                "source_id": _optional_int(raw.get("id")),
                "name": name,
                "label": label,
                "zh_label": zh_label,
                "display_name": display_name,
                "damage": damage,
                "amount": amount,
                "unit": unit,
                "max_stack": _optional_int(raw.get("maxSize")),
                "is_craftable": is_craftable,
                "craftable_key": str(raw.get("craftableKey", "")).strip(),
                "mapped_item_key": mapped_item_key,
                "ore_names": ore_names,
                "aliases": {alias for alias in aliases if alias},
            }
            continue

        current = aggregated[key]
        current["amount"] += amount
        current["is_craftable"] = current["is_craftable"] or is_craftable
        current["aliases"].update(alias for alias in aliases if alias)
        if not current["zh_label"] and zh_label:
            current["zh_label"] = zh_label
            current["display_name"] = display_name

    normalized: list[StockRecord] = []
    for key in order:
        raw = aggregated[key]
        normalized.append(
            StockRecord(
                key=raw["key"],
                kind=raw["kind"],
                source_id=raw["source_id"],
                name=raw["name"],
                label=raw["label"],
                zh_label=raw["zh_label"],
                display_name=raw["display_name"],
                damage=raw["damage"],
                amount=raw["amount"],
                unit=raw["unit"],
                max_stack=raw["max_stack"],
                is_craftable=raw["is_craftable"],
                craftable_key=raw["craftable_key"],
                mapped_item_key=raw["mapped_item_key"],
                ore_names=raw["ore_names"],
                aliases=tuple(sorted(raw["aliases"])),
            )
        )
    return tuple(normalized)


def _normalize_cpus(records: Iterable[Mapping[str, Any]]) -> tuple[CpuRecord, ...]:
    cpus: list[CpuRecord] = []
    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        output = raw.get("output")
        output_label = ""
        if isinstance(output, Mapping):
            output_label = _clean_label(
                output.get("zhLabel") or output.get("label") or output.get("name")
            )
        active = raw.get("active")
        active_stacks = 0
        if isinstance(active, Mapping):
            active_stacks = _as_int(active.get("count"))
            active_items = active.get("items")
            if not active_stacks and isinstance(active_items, list):
                active_stacks = len(active_items)
        cpus.append(
            CpuRecord(
                id=str(raw.get("id", "")),
                name=str(raw.get("name", "")),
                busy=bool(raw.get("busy", False)),
                status=str(raw.get("status", "")),
                cpu_index=_optional_int(raw.get("cpuIndex")),
                storage=_optional_int(raw.get("storage")),
                co_processors=_optional_int(raw.get("coProcessors")),
                output=output_label,
                active_stacks=active_stacks,
            )
        )
    return tuple(cpus)


def normalize_ae_state(state: FetchedAEState) -> InventorySnapshot:
    payload = state.payload
    return InventorySnapshot(
        items=_normalize_records(payload["items"]["result"], kind="item"),
        fluids=_normalize_records(payload["fluids"]["result"], kind="fluid"),
        craftables=_normalize_records(
            payload["craftables"]["result"],
            kind="item",
            catalog=True,
        ),
        cpus=_normalize_cpus(payload["cpus"]),
        guest=bool(payload.get("guest", False)),
        read_only=bool(payload.get("readOnly", True)),
        fetched_at=state.fetched_at,
        source_url=state.source_url,
        cache_age_seconds=state.cache_age_seconds,
        from_cache=state.from_cache,
    )


def _entry_aliases(record: StockRecord) -> tuple[str, ...]:
    return (
        *record.aliases,
        record.display_name,
        record.zh_label,
        record.label,
        record.name,
        record.mapped_item_key,
        record.craftable_key,
    )


def _score(record: StockRecord, query: str) -> int:
    folded = _normalize_text(query)
    compact = _compact_text(query)
    if not folded:
        return 0
    aliases = [_normalize_text(alias) for alias in _entry_aliases(record) if alias]
    compact_aliases = [_compact_text(alias) for alias in aliases if alias]
    if folded in aliases or compact in compact_aliases:
        return 100
    if any(alias.startswith(folded) for alias in aliases):
        return 80
    if any(compact and alias.startswith(compact) for alias in compact_aliases):
        return 75
    if any(folded in alias for alias in aliases):
        return 65
    if any(compact and compact in alias for alias in compact_aliases):
        return 60
    return 0


def search_entries(
    records: Sequence[StockRecord],
    query: str,
    *,
    limit: int | None = None,
) -> list[StockRecord]:
    scored = [(_score(record, query), record) for record in records]
    matches = [(score, record) for score, record in scored if score > 0]
    matches.sort(
        key=lambda item: (
            -item[0],
            -item[1].amount,
            item[1].display_name.casefold(),
        )
    )
    result = [record for _, record in matches]
    return result[:limit] if limit is not None else result


def catalog_entity_mentions(
    snapshot: InventorySnapshot,
    text: str,
    *,
    limit: int = 4,
) -> list[str]:
    """Recognize inventory entities mentioned anywhere in a natural sentence."""
    folded = _normalize_text(text)
    if not folded:
        return []
    scores: dict[str, float] = {}

    def add(mention: str, score: float) -> None:
        mention = mention.strip()
        if (
            not mention
            or mention in _GENERIC_ENTITY_TERMS
            or mention not in folded
        ):
            return
        scores[mention] = max(scores.get(mention, 0.0), score)

    for record in (*snapshot.items, *snapshot.fluids, *snapshot.craftables):
        aliases = {
            _normalize_text(value)
            for value in (record.display_name, record.zh_label, record.label)
            if value
        }
        for alias in aliases:
            if not alias:
                continue
            if alias in folded:
                add(alias, 100 + len(alias))
            base = re.sub(r"[（(][^）)]*[）)]$", "", alias).strip()
            roots = []
            for suffix in _ENTITY_SUFFIXES:
                if base.endswith(suffix) and len(base) > len(suffix):
                    roots.append(base[: -len(suffix)].strip())
                    break
            for root in roots:
                if (
                    root
                    and len(root) <= 6
                    and root not in _GENERIC_ENTITY_TERMS
                    and root in folded
                ):
                    add(root, 50 + len(root) * 8)

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0]),
    )
    return [mention for mention, _ in ranked[:limit]]


def _records_for_kind(
    snapshot: InventorySnapshot,
    kind: str,
) -> tuple[Sequence[StockRecord], Sequence[StockRecord]]:
    if kind == "item":
        return snapshot.items, snapshot.craftables
    if kind == "fluid":
        return snapshot.fluids, ()
    return (*snapshot.items, *snapshot.fluids), snapshot.craftables


def _resolve(
    snapshot: InventorySnapshot,
    query: str,
    *,
    kind: str,
) -> _Resolution:
    stock_records, catalog_records = _records_for_kind(snapshot, kind)
    stock_matches = search_entries(stock_records, query)
    catalog_matches = search_entries(catalog_records, query)

    if stock_matches:
        best_score = _score(stock_matches[0], query)
        best = tuple(
            record for record in stock_matches if _score(record, query) == best_score
        )
        if best_score == 100 or len(best) == 1:
            exact_catalog = tuple(
                record
                for record in catalog_matches
                if _score(record, query) == 100
            )
            return _Resolution(
                status="matched",
                matches=best,
                catalog_matches=exact_catalog,
                score=best_score,
            )
        return _Resolution(
            status="ambiguous",
            ambiguous=best,
            score=best_score,
        )

    if catalog_matches:
        best_score = _score(catalog_matches[0], query)
        best = tuple(
            record
            for record in catalog_matches
            if _score(record, query) == best_score
        )
        if best_score == 100 or len(best) == 1:
            return _Resolution(
                status="matched",
                catalog_matches=best,
                score=best_score,
            )
        return _Resolution(
            status="ambiguous",
            ambiguous=best,
            score=best_score,
        )

    return _Resolution(status="missing")


def _candidate_dict(record: StockRecord) -> dict[str, Any]:
    return {
        "kind": record.kind,
        "key": record.key,
        "display_name": record.display_name,
        "name": record.name,
        "damage": record.damage,
        "amount": record.amount,
        "unit": record.unit,
    }


def lookup_stock(
    snapshot: InventorySnapshot,
    query: str,
    *,
    kind: str = "auto",
) -> dict[str, Any]:
    """Resolve one stock lookup without inventing a required quantity."""
    query = str(query or "").strip()
    if not query:
        raise ValueError("query cannot be empty")
    if kind not in _ALLOWED_KINDS:
        raise ValueError("kind must be auto, item, or fluid")

    stock_records, _ = _records_for_kind(snapshot, kind)
    matches = search_entries(stock_records, query)
    if not matches:
        return {
            "query": query,
            "status": "missing",
            "available": 0,
            "unit": "auto",
            "matches": [],
            "candidates": [],
        }

    best_score = _score(matches[0], query)
    best = tuple(
        record for record in matches if _score(record, query) == best_score
    )
    if best_score != 100 and len(best) > 1:
        return {
            "query": query,
            "status": "ambiguous",
            "available": None,
            "unit": "auto",
            "matches": [],
            "candidates": [_candidate_dict(record) for record in best[:12]],
        }

    kinds = {record.kind for record in best}
    if len(kinds) > 1:
        return {
            "query": query,
            "status": "ambiguous",
            "available": None,
            "unit": "auto",
            "matches": [],
            "candidates": [_candidate_dict(record) for record in best[:12]],
        }
    resolved_kind = next(iter(kinds), "item")
    return {
        "query": query,
        "status": "matched",
        "available": sum(record.amount for record in best),
        "unit": "mB" if resolved_kind == "fluid" else "item",
        "matches": [_candidate_dict(record) for record in best],
        "candidates": [],
    }


def _capacity_sentence(capacity: Mapping[str, Any]) -> str:
    total = _as_int(capacity.get("total"))
    free = _as_int(capacity.get("free"))
    if total <= 0:
        return "当前未读取到合成 CPU 状态。"
    if free > 0:
        return f"当前 {free}/{total} 台合成 CPU 空闲。"
    return f"当前 {total} 台合成 CPU 均在忙，补产可能需要等待。"


def _unit_label(unit: str) -> str:
    return "个" if unit == "item" else "mB"


def _validate_requirement(item: Mapping[str, Any], index: int) -> tuple[str, int, str, str]:
    query = str(item.get("query", item.get("item", ""))).strip()
    if not query:
        raise ValueError(f"requirements[{index}].query cannot be empty")
    if len(query) > 200:
        raise ValueError(f"requirements[{index}].query is too long")
    required = _as_int(item.get("required"))
    if required <= 0:
        raise ValueError(f"requirements[{index}].required must be positive")
    kind = str(item.get("kind", "auto")).strip() or "auto"
    unit = str(item.get("unit", "auto")).strip() or "auto"
    if kind not in _ALLOWED_KINDS:
        raise ValueError(f"requirements[{index}].kind must be auto, item, or fluid")
    if unit not in _ALLOWED_UNITS:
        raise ValueError(f"requirements[{index}].unit must be auto, item, or mB")
    return query, required, kind, unit


def build_advice(
    snapshot: InventorySnapshot,
    requirements: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build evidence-backed replenishment advice for requested quantities."""
    if not isinstance(requirements, Sequence) or isinstance(requirements, str):
        raise ValueError("requirements must be a list")
    if not 1 <= len(requirements) <= 20:
        raise ValueError("requirements must contain between 1 and 20 entries")

    capacity = snapshot.capacity()
    capacity_text = _capacity_sentence(capacity)
    advice_items: list[dict[str, Any]] = []

    for index, requirement in enumerate(requirements):
        if not isinstance(requirement, Mapping):
            raise ValueError(f"requirements[{index}] must be an object")
        query, required, kind, unit = _validate_requirement(requirement, index)
        resolution = _resolve(snapshot, query, kind=kind)
        confidence = (
            "high"
            if resolution.score == 100 and resolution.status == "matched"
            else "medium"
            if resolution.status == "matched"
            else "low"
        )

        if resolution.status == "ambiguous":
            candidates = [
                _candidate_dict(record) for record in resolution.ambiguous[:8]
            ]
            advice_items.append(
                {
                    "query": query,
                    "status": "ambiguous",
                    "required": required,
                    "unit": unit,
                    "available": None,
                    "shortfall": None,
                    "craftable": None,
                    "priority": "normal",
                    "confidence": "low",
                    "action": "匹配到多个库存项，请使用更精确的中文名、注册名、Meta 或区分码后重试。",
                    "candidates": candidates,
                    "evidence": {
                        "type": "live_ae_inventory",
                        "observed_at": snapshot.fetched_at,
                        "source_url": snapshot.source_url,
                        "matched_keys": [],
                    },
                }
            )
            continue

        if resolution.status == "missing":
            advice_items.append(
                {
                    "query": query,
                    "status": "missing",
                    "required": required,
                    "unit": unit,
                    "available": 0,
                    "shortfall": required,
                    "craftable": False,
                    "priority": "high",
                    "confidence": "low",
                    "action": "库存中没有匹配项，也未找到同名可合成样板；请提供更准确的物品 ID 或先在 AE 中确认名称。",
                    "candidates": [],
                    "evidence": {
                        "type": "live_ae_inventory",
                        "observed_at": snapshot.fetched_at,
                        "source_url": snapshot.source_url,
                        "matched_keys": [],
                    },
                }
            )
            continue

        matches = resolution.matches
        catalog_matches = resolution.catalog_matches
        matched_kinds = {record.kind for record in matches}
        resolved_kind = next(iter(matched_kinds), "item")
        actual_unit = "mB" if resolved_kind == "fluid" else "item"
        if unit != "auto" and unit != actual_unit:
            advice_items.append(
                {
                    "query": query,
                    "status": "unit_mismatch",
                    "required": required,
                    "unit": unit,
                    "available": None,
                    "shortfall": None,
                    "craftable": None,
                    "priority": "normal",
                    "confidence": confidence,
                    "action": f"匹配项的单位是 {actual_unit}，与请求单位 {unit} 不一致。",
                    "candidates": [_candidate_dict(record) for record in matches],
                    "evidence": {
                        "type": "live_ae_inventory",
                        "observed_at": snapshot.fetched_at,
                        "source_url": snapshot.source_url,
                        "matched_keys": [record.key for record in matches],
                    },
                }
            )
            continue

        available = sum(record.amount for record in matches)
        craftable = bool(catalog_matches) or any(
            record.is_craftable for record in matches
        )
        shortfall = max(0, required - available)
        unit_label = _unit_label(actual_unit)
        if shortfall == 0:
            status = "sufficient"
            priority = "none"
            action = (
                f"现有 {available} {unit_label}，满足所需 "
                f"{required} {unit_label}，无需补产。"
            )
        elif craftable:
            status = "insufficient"
            priority = "high" if available / required <= 0.25 else "normal"
            action = (
                f"库存缺口为 {shortfall} {unit_label}。"
                "AE 中存在可合成样板，建议从合成终端申请补产。"
                f"{capacity_text}"
            )
        else:
            status = "insufficient"
            priority = "high" if available / required <= 0.25 else "normal"
            action = (
                f"库存缺口为 {shortfall} {unit_label}。"
                "AE 未把匹配项标记为可合成，建议检查原料或手动补充。"
            )

        advice_items.append(
            {
                "query": query,
                "status": status,
                "required": required,
                "unit": actual_unit,
                "available": available,
                "shortfall": shortfall,
                "craftable": craftable,
                "priority": priority,
                "confidence": confidence,
                "action": action,
                "matched_items": [
                    _candidate_dict(record) for record in matches
                ]
                or [_candidate_dict(record) for record in catalog_matches[:8]],
                "evidence": {
                    "type": "live_ae_inventory",
                    "observed_at": snapshot.fetched_at,
                    "source_url": snapshot.source_url,
                    "matched_keys": [record.key for record in matches],
                    "craftable_keys": [
                        record.craftable_key
                        for record in catalog_matches
                        if record.craftable_key
                    ],
                },
            }
        )

    shortages = sum(
        item["status"] in {"insufficient", "missing"} for item in advice_items
    )
    ambiguous = sum(item["status"] == "ambiguous" for item in advice_items)
    if shortages:
        summary = f"发现 {shortages} 项库存不足，优先处理高优先级缺口。"
    elif ambiguous:
        summary = f"有 {ambiguous} 项名称存在歧义，需要补充精确名称。"
    else:
        summary = "所有查询项库存均满足需求。"

    return {
        "as_of": snapshot.fetched_at,
        "source": {
            "name": "GTNH OC-AE Agent",
            "url": snapshot.source_url,
            "guest": snapshot.guest,
            "read_only": snapshot.read_only,
            "cache_age_seconds": snapshot.cache_age_seconds,
            "from_cache": snapshot.from_cache,
        },
        "inventory_summary": snapshot.summary_dict()["counts"],
        "crafting_capacity": capacity,
        "summary": summary,
        "advice": advice_items,
    }

"""Discover and route GTNH calculators without asking the LLM to do arithmetic."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_SPACE = re.compile(r"\s+")


def _compact(value: str) -> str:
    return _SPACE.sub("", str(value or "")).casefold()


@dataclass(frozen=True)
class CalculatorEntry:
    id: str
    name: str
    kind: str
    aliases: tuple[str, ...]
    url: str
    use_when: str
    inputs: tuple[str, ...]
    caveat: str
    source: str

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "CalculatorEntry":
        return cls(
            id=str(row.get("id") or ""),
            name=str(row.get("name") or ""),
            kind=str(row.get("kind") or ""),
            aliases=tuple(
                str(item).strip()
                for item in row.get("aliases", [])
                if str(item).strip()
            ),
            url=str(row.get("url") or ""),
            use_when=str(row.get("use_when") or ""),
            inputs=tuple(
                str(item).strip()
                for item in row.get("inputs", [])
                if str(item).strip()
            ),
            caveat=str(row.get("caveat") or ""),
            source=str(row.get("source") or ""),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "aliases": list(self.aliases),
            "url": self.url,
            "use_when": self.use_when,
            "inputs": list(self.inputs),
            "caveat": self.caveat,
            "source": self.source,
        }


class CalculatorRegistry:
    """Resolve calculator names and aliases from a versioned local registry."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.schema = ""
        self.version = ""
        self.entries: tuple[CalculatorEntry, ...] = ()
        if self.path and self.path.is_file():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self.schema = str(payload.get("schema") or "")
            self.version = str(payload.get("version") or "")
            self.entries = tuple(
                CalculatorEntry.from_dict(row)
                for row in payload.get("calculators", [])
                if isinstance(row, Mapping)
            )

    @property
    def available(self) -> bool:
        return bool(self.entries)

    def resolve(self, query: str) -> CalculatorEntry | None:
        compact_query = _compact(query)
        matches: list[tuple[int, CalculatorEntry]] = []
        for entry in self.entries:
            aliases = (entry.name, *entry.aliases)
            matched = [
                len(_compact(alias))
                for alias in aliases
                if _compact(alias) and _compact(alias) in compact_query
            ]
            if matched:
                matches.append((max(matched), entry))
        return max(matches, key=lambda item: item[0])[1] if matches else None

    @staticmethod
    def is_catalog_query(query: str) -> bool:
        value = str(query or "")
        has_catalog_name = bool(re.search(r"计算器|规划器|计算表", value))
        asks_for_list = bool(
            re.search(r"有哪些|有什么|清单|列表|哪些|推荐哪个|都有哪些|合集", value)
        )
        return has_catalog_name and (
            asks_for_list or len(_compact(value)) <= 10
        )

    def render_entry(self, entry: CalculatorEntry) -> str:
        inputs = "、".join(entry.inputs) if entry.inputs else "按页面字段填写"
        lines = [
            f"这个问题应使用「{entry.name}」：{entry.use_when}",
            f"需要准备：{inputs}。",
        ]
        if entry.url:
            lines.append(f"入口：{entry.url}")
        if entry.caveat:
            lines.append(f"注意：{entry.caveat}")
        return "\n".join(lines)

    def render_catalog(self) -> str:
        grouped: dict[str, list[CalculatorEntry]] = {}
        for entry in self.entries:
            grouped.setdefault(entry.kind, []).append(entry)
        labels = {
            "local_deterministic": "本地确定计算",
            "wiki_calculator": "Wiki 计算器",
            "external_calculator": "外部计算器",
            "external_planner": "产线/基地规划器",
            "spreadsheet": "表格计算器",
            "in_game_tool": "游戏内工具",
        }
        lines = ["GTNH 2.9 可按用途选择这些计算入口："]
        for kind in (
            "local_deterministic",
            "wiki_calculator",
            "spreadsheet",
            "external_planner",
            "external_calculator",
            "in_game_tool",
        ):
            rows = grouped.get(kind, [])
            if not rows:
                continue
            lines.append(f"{labels[kind]}：")
            for entry in rows:
                suffix = f" {entry.url}" if entry.url else ""
                lines.append(f"- {entry.name}：{entry.use_when}{suffix}")
        lines.append(
            "告诉我具体机器、目标产物或产线，我会先判断该用哪一个；"
            "明确说明参数的计算优先使用本地能力。"
        )
        return "\n".join(lines)

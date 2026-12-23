"""Structured Wiki entity, alias, and multiblock lookup."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

_SPACE = re.compile(r"\s+")
_LATIN = re.compile(r"[a-zA-Z0-9]")
_STRUCTURE_CUE = re.compile(
    r"(?:方块|结构|尺寸|几层|主机位置|控制器位置|怎么搭|如何搭|"
    r"需要多少|要多少|多少块|几块|材料表|备料)"
)


def _compact(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return _SPACE.sub("", normalized)


def _is_ascii_alias(value: str) -> bool:
    return bool(value and _LATIN.search(value) and not re.search(r"[\u4e00-\u9fff]", value))


def _alias_in_query(alias: str, query: str, alias_type: str) -> bool:
    if not alias:
        return False
    if _is_ascii_alias(alias):
        haystack = str(query or "")
        needle = alias
        mixed_case_short = (
            len(alias) <= 8
            and any(char.isupper() for char in alias)
            and any(char.islower() for char in alias)
        )
        if alias_type == "abbreviation" or mixed_case_short:
            return bool(
                re.search(
                    r"(?<![A-Za-z0-9])"
                    + re.escape(needle)
                    + r"(?![A-Za-z0-9])",
                    haystack,
                )
            )
        return bool(
            re.search(
                r"(?<![a-z0-9])"
                + re.escape(needle.casefold())
                + r"(?![a-z0-9])",
                haystack.casefold(),
            )
        )
    return _compact(alias) in _compact(query)


def _valid_alias(value: str) -> bool:
    normalized = _compact(value)
    alphanumeric = re.findall(r"[a-z0-9\u4e00-\u9fff]", normalized)
    return len(alphanumeric) >= 2 and not normalized.startswith(("template:", "category:"))


@dataclass(frozen=True)
class CatalogAliasMatch:
    alias: str
    normalized: str
    title: str
    target_id: str
    language: str
    alias_type: str
    score: float
    url: str
    updated: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "title": self.title,
            "target_id": self.target_id,
            "language": self.language,
            "alias_type": self.alias_type,
            "url": self.url,
            "updated": self.updated,
        }


class WikiCatalog:
    """Load the derived structured Wiki library without touching source pages."""

    def __init__(
        self,
        *,
        multiblock_path: str | Path,
        alias_path: str | Path,
        block_alias_path: str | Path | None = None,
    ) -> None:
        self.multiblock_path = Path(multiblock_path)
        self.alias_path = Path(alias_path)
        self.block_alias_path = (
            Path(block_alias_path) if block_alias_path else None
        )
        self.multiblocks = self._read_jsonl(self.multiblock_path)
        self.aliases = self._read_jsonl(self.alias_path)
        self.block_aliases: list[dict[str, Any]] | None = None
        self._multiblock_by_id: dict[str, list[dict[str, Any]]] = {}
        for record in self.multiblocks:
            key = str(record.get("entity_id") or "")
            if key:
                self._multiblock_by_id.setdefault(key, []).append(record)

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @property
    def available(self) -> bool:
        return bool(self.multiblocks and self.aliases)

    @staticmethod
    def prefers_chinese(query: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", query))

    def resolve_alias(self, query: str, limit: int = 8) -> list[CatalogAliasMatch]:
        preferred = "zh" if self.prefers_chinese(query) else "en"
        matches: dict[tuple[str, str], CatalogAliasMatch] = {}
        for record in self.aliases:
            alias = str(record.get("alias") or record.get("target_title") or "")
            if not _valid_alias(alias):
                continue
            alias_type = str(record.get("alias_type") or "")
            if not _alias_in_query(alias, query, alias_type):
                continue
            title = str(record.get("target_title") or record.get("target_base_title") or "")
            if not title:
                continue
            normalized = str(record.get("normalized") or _compact(alias))
            score = float(len(normalized))
            if _compact(query) == normalized:
                score += 100.0
            elif _compact(query).startswith(normalized):
                score += 35.0
            if str(record.get("language") or "") == preferred:
                score += 12.0
            if alias_type in {"canonical", "title"}:
                score += 8.0
            if record.get("ambiguous"):
                score -= 18.0
            candidate = CatalogAliasMatch(
                alias=alias,
                normalized=normalized,
                title=title,
                target_id=str(record.get("entity_id") or ""),
                language=str(record.get("language") or ""),
                alias_type=alias_type,
                score=score,
                url=str(record.get("url") or ""),
                updated=str(record.get("updated") or ""),
            )
            key = (candidate.title.casefold(), candidate.language)
            previous = matches.get(key)
            if previous is None or candidate.score > previous.score:
                matches[key] = candidate
        return sorted(
            matches.values(),
            key=lambda item: (-item.score, item.title.casefold()),
        )[:limit]

    @staticmethod
    def _record_alias_score(record: Mapping[str, Any], query: str) -> float:
        preferred = "zh" if WikiCatalog.prefers_chinese(query) else "en"
        values = [
            str(record.get("title") or ""),
            str(record.get("english_name") or ""),
            *[str(item) for item in record.get("aliases", [])],
        ]
        best = 0.0
        for alias in values:
            if not _valid_alias(alias):
                continue
            if not _alias_in_query(alias, query, "canonical"):
                continue
            score = float(len(_compact(alias)))
            if _compact(query) == _compact(alias):
                score += 100.0
            if str(record.get("language") or "") == preferred:
                score += 20.0
            best = max(best, score)
        return best

    def resolve_multiblock(self, query: str) -> dict[str, Any] | None:
        if not self.multiblocks:
            return None
        scored = [
            (self._record_alias_score(record, query), record)
            for record in self.multiblocks
        ]
        scored = [item for item in scored if item[0] > 0]
        if not scored:
            return None
        scored.sort(
            key=lambda item: (
                -item[0],
                str(item[1].get("language") or "") != (
                    "zh" if self.prefers_chinese(query) else "en"
                ),
                str(item[1].get("title") or ""),
            )
        )
        return scored[0][1]

    def resolve_alias_multiblock(self, query: str) -> dict[str, Any] | None:
        direct = self.resolve_multiblock(query)
        if direct is not None:
            return direct
        for match in self.resolve_alias(query):
            records = self._multiblock_by_id.get(match.target_id, [])
            if records:
                return sorted(
                    records,
                    key=lambda record: (
                        str(record.get("language") or "")
                        != ("zh" if self.prefers_chinese(query) else "en")
                    ),
                )[0]
            normalized_title = _compact(match.title)
            for record in self.multiblocks:
                candidates = {
                    _compact(str(record.get("title") or "")),
                    _compact(str(record.get("english_name") or "")),
                }
                if normalized_title in candidates:
                    return record
        return None

    @staticmethod
    def is_structure_question(query: str) -> bool:
        return bool(_STRUCTURE_CUE.search(query))

    @staticmethod
    def render_structure(record: Mapping[str, Any]) -> str:
        title = str(record.get("title") or "未知多方块")
        english = str(record.get("english_name") or "").strip()
        heading = f"{title}（{english}）" if english and english != title else title
        lines = [f"{heading}的结构数据："]
        if record.get("size"):
            lines.append(f"尺寸：{record['size']}")
        if record.get("controller_position"):
            lines.append(f"控制器位置：{record['controller_position']}")
        if record.get("stage"):
            lines.append(f"阶段：{record['stage']}")
        components = [
            item for item in record.get("components", []) if isinstance(item, Mapping)
        ]
        if components:
            lines.append("逐部件数量：")
        for item in components:
            name = str(item.get("name") or "未知部件")
            quantity = str(item.get("quantity_raw") or "").strip()
            if not quantity:
                minimum = item.get("minimum")
                maximum = item.get("maximum")
                if item.get("unbounded"):
                    quantity = f"{minimum or 0}+"
                elif maximum is not None and minimum != maximum:
                    quantity = f"{minimum}-{maximum}"
                elif minimum is not None:
                    quantity = str(minimum)
            note = str(item.get("note") or "").strip()
            suffix = f"（{note}）" if note else ""
            lines.append(f"- {name}：{quantity or '页面未给出明确数量'}{suffix}")
        if record.get("has_unbounded_block_quantities"):
            lines.append(
                "注意：带“+”的仓室或总线是可选/可扩展数量，不能把所有上限直接相加。"
            )
        elif record.get("minimum_total_blocks") is not None:
            lines.append(
                f"页面列出的最低合计约为 {record['minimum_total_blocks']} 个方块；"
                "不同等级或可选结构仍以逐部件表为准。"
            )
        return "\n".join(lines)

    def load_block_aliases(self) -> list[dict[str, Any]]:
        if self.block_aliases is None:
            self.block_aliases = (
                self._read_jsonl(self.block_alias_path)
                if self.block_alias_path
                else []
            )
        return self.block_aliases

    def resolve_block(self, query: str) -> dict[str, Any] | None:
        rows = self.load_block_aliases()
        preferred = "zh" if self.prefers_chinese(query) else "en"
        matches: list[tuple[float, dict[str, Any]]] = []
        for record in rows:
            alias = str(record.get("alias") or "")
            if not _valid_alias(alias):
                continue
            if not _alias_in_query(alias, query, "canonical"):
                continue
            score = float(len(_compact(alias)))
            if str(record.get("language") or "") == preferred:
                score += 8.0
            matches.append((score, record))
        if not matches:
            return None
        return max(matches, key=lambda item: item[0])[1]

    def canonical_terms(self, query: str, limit: int = 6) -> list[str]:
        values: list[str] = []
        for match in self.resolve_alias(query):
            if match.title not in values:
                values.append(match.title)
            if len(values) >= limit:
                break
        return values

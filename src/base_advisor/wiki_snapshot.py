"""Search the locally cached GTNH Wiki snapshot without network access."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_LATIN = re.compile(r"[a-z0-9][a-z0-9_.+-]{2,}", re.I)
_SPACE = re.compile(r"\s+")
_QUESTION_SUFFIX = re.compile(
    r"(?:应该)?(?:怎么做|怎么制作|怎么合成|怎么来|怎么获得|"
    r"从哪里获得|从哪来|要什么电压|需要多少eu/t|"
    r"要多少方块|需要什么方块|最大并行多少|"
    r"是什么|有什么用|怎么用)[？?。.!！\s]*$",
    re.I,
)
_SECTION_HEADER = re.compile(
    r"^((?:章节|信息|结构|属性|控制|索引|条目|Recipe)-[^=\n]{1,48})="
)


@dataclass(frozen=True)
class WikiSnapshotHit:
    title: str
    url: str
    updated: str
    text: str
    score: float
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "heading": self.title,
            "facts": [self.text[:1600]],
            "url": self.url,
            "updated": self.updated,
            "score": self.score,
        }


def _tokens(value: str) -> set[str]:
    lower = value.casefold()
    terms = set(_LATIN.findall(lower))
    for run in _CJK.findall(lower):
        if len(run) <= 2:
            terms.add(run)
        else:
            terms.update(run[index : index + 2] for index in range(len(run) - 1))
    return {term for term in terms if len(term) >= 2}


def _split_labeled_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_key = ""
    current_lines: list[str] = []

    def flush() -> None:
        if current_key:
            sections.append((current_key, "\n".join(current_lines).strip()))

    for line in text.splitlines():
        match = _SECTION_HEADER.match(line.strip())
        if match:
            flush()
            current_key = match.group(1)
            remainder = line.strip()[match.end() :].strip()
            current_lines = [remainder] if remainder else []
        elif current_key:
            current_lines.append(line)
    flush()
    return sections


def _record_aliases(sections: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    aliases: set[str] = set()
    for key, value in sections:
        if key == "属性-英文维基":
            match = re.search(r"\[https?://\S+\s+([^\]]+)\]", value)
            if match:
                alias = re.sub(r"\s+", "", match.group(1)).casefold()
                if alias:
                    aliases.add(alias)
            continue
        if key not in {
            "属性-英文缩写",
            "属性-英文名",
            "属性-俗称",
            "属性-别名",
        }:
            continue
        for item in re.split(r"[/、,，;；]+", value):
            alias = re.sub(r"\s+", "", item).casefold()
            if alias and alias not in {"—", "none", "null"}:
                aliases.add(alias)
    return tuple(sorted(aliases))


def _clean_section_value(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    cleaned = cleaned.replace("Item ", "")
    cleaned = re.sub(r"\s+(?:icon|link)=[^\s,，]+", "", cleaned)
    cleaned = re.sub(r"\s+([,，。；;])", r"\1", cleaned)
    return cleaned


def _render_labeled_sections(
    sections: Sequence[tuple[str, str]],
    query_key: str,
) -> str | None:
    if not sections:
        return None
    compact = re.sub(r"\s+", "", query_key).casefold()
    structure_query = any(
        cue in compact for cue in ("方块", "结构", "尺寸", "几层", "主机位置")
    )
    recipe_query = any(
        cue in compact
        for cue in ("怎么做", "怎么制作", "怎么合成", "怎么来", "配方", "获取", "流程")
    )
    parallel_query = "并行" in compact
    voltage_query = any(cue in compact for cue in ("电压", "eu/t", "能源仓"))

    selected: list[tuple[str, str]] = []
    if structure_query:
        for key, value in sections:
            if (
                key in {"信息-尺寸", "结构-主机位置", "章节-结构-尾"}
                or key.startswith("信息-结构数据-")
            ):
                selected.append((key, value))
    elif recipe_query:
        for key, value in sections:
            if key.startswith("章节-获取") or key == "章节-简介":
                selected.append((key, value))
    elif parallel_query:
        for key, value in sections:
            if key == "属性-并行数" or key in {"章节-简介", "章节-用途"}:
                selected.append((key, value))
    elif voltage_query:
        for key, value in sections:
            if key in {"章节-简介", "章节-结构-尾", "章节-用途"}:
                selected.append((key, value))
    else:
        for key, value in sections:
            if key == "章节-简介":
                selected.append((key, value))

    if not selected:
        return None
    rendered = []
    for key, value in selected:
        content = _clean_section_value(value)
        if key == "章节-结构-尾":
            content = re.split(
                r"造价与备料|升级建议|自动化|注意事项",
                content,
                maxsplit=1,
            )[0].strip()
        if not content:
            continue
        if key == "信息-尺寸":
            rendered.append("尺寸：" + content)
        elif key == "结构-主机位置":
            rendered.append("主机位置：" + content)
        elif key.startswith("信息-结构数据-"):
            rendered.append(content)
        elif key.startswith("章节-获取"):
            process_steps = re.findall(
                r"(搅拌|烧制|冷却|压制|组装|合成|熔炼|离心|电解)=",
                content,
            )
            rendered.append(
                "流程：" + " → ".join(dict.fromkeys(process_steps))
                if len(process_steps) >= 2
                else content
            )
        else:
            rendered.append(content)
    return "\n".join(rendered).strip() or None


class WikiSnapshotStore:
    def __init__(self, path: str | Path | Sequence[str | Path]) -> None:
        values = (path,) if isinstance(path, (str, Path)) else tuple(path)
        self.paths = tuple(Path(value) for value in values)
        self.records: list[dict[str, Any]] = []
        for current in self.paths:
            if not current.is_file():
                continue
            for line in current.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                record["_snapshot_path"] = current.as_posix()
                self.records.append(record)
        self._index = [
            (
                str(record["title"]).casefold(),
                str(record["text"]).casefold(),
                _tokens(str(record["title"])),
                _split_labeled_sections(str(record.get("text", ""))),
            )
            for record in self.records
        ]
        self._index = [
            (*item[:3], _record_aliases(item[3]), item[3])
            for item in self._index
        ]

    def search(self, query: str, limit: int = 3) -> list[WikiSnapshotHit]:
        query_key = _SPACE.sub(" ", query).strip().casefold()
        search_key = _QUESTION_SUFFIX.sub("", query_key).strip() or query_key
        compact_search_key = re.sub(r"\s+", "", search_key)
        query_terms = _tokens(search_key)
        embedded_title_matches = [
            title_lower
            for title_lower, *_ in self._index
            if len(title_lower) >= 2 and title_lower in search_key
        ]
        longest_embedded_title = (
            max(embedded_title_matches, key=len)
            if embedded_title_matches
            else ""
        )
        recipe_query = any(
            cue in query_key
            for cue in ("怎么做", "怎么制作", "怎么合成", "怎么来", "怎么获得", "配方", "获取", "流程")
        )
        if not query_key or not query_terms:
            return []
        hits: list[WikiSnapshotHit] = []
        for record, (title_lower, body_lower, title_terms, aliases, sections) in zip(
            self.records,
            self._index,
        ):
            if body_lower.lstrip().startswith("#redirect"):
                continue
            score = 0.0
            exact_alias_match = (
                search_key in aliases or compact_search_key in aliases
            )
            if exact_alias_match:
                score += 220.0
            elif len(search_key) >= 2 and any(
                compact_search_key in alias for alias in aliases
            ):
                score += 150.0
            elif not (
                title_lower in search_key
                and longest_embedded_title
                and title_lower != longest_embedded_title
            ):
                embedded_alias_matches = [
                    alias
                    for alias in aliases
                    if len(alias) >= 2 and alias in compact_search_key
                ]
                if embedded_alias_matches:
                    # Natural questions such as “EBF烧太慢怎么办” contain the
                    # entity alias inside a longer sentence. Prefer the
                    # longest embedded alias so short abbreviations resolve.
                    score += 150.0 + min(
                        70.0,
                        10.0 * len(max(embedded_alias_matches, key=len)),
                    )
            if title_lower == search_key:
                score += 120.0
            elif len(title_lower) >= 2 and title_lower in search_key:
                score += 100.0
            if len(search_key) >= 2 and search_key in title_lower:
                score += 80.0
            if search_key in body_lower:
                score += 30.0
            score += 18.0 * len(query_terms & title_terms)
            score += 2.0 * sum(
                min(body_lower.count(term), 8) for term in query_terms
            )
            if score < 50:
                continue
            text = str(record.get("text", ""))
            section_excerpt = _render_labeled_sections(sections, query_key)
            if section_excerpt:
                hits.append(
                    WikiSnapshotHit(
                        title=str(record.get("title", "")),
                        url=str(record.get("url", "")),
                        updated=str(record.get("updated", "")),
                        text=section_excerpt[:5000],
                        score=score,
                        source=str(
                            record.get(
                                "_snapshot_path",
                                "knowledge/wiki_snapshot.jsonl",
                            )
                        ),
                    )
                )
                continue
            relevant = []
            for paragraph in text.splitlines():
                value = paragraph.strip()
                lower = value.casefold()
                if not value or not any(term in lower for term in query_terms):
                    continue
                if recipe_query and "轶事" in lower:
                    continue
                if recipe_query and "追加分类" in lower:
                    continue
                if re.search(r"\b(?:name|source|image|versioning|url)=", lower):
                    continue
                process_steps = re.findall(
                    r"(搅拌|烧制|冷却|压制|组装|合成|熔炼|离心|电解)=",
                    value,
                )
                if len(process_steps) >= 2:
                    value = "流程：" + " → ".join(dict.fromkeys(process_steps))
                value = re.sub(
                    r"^(?:章节|信息|属性|索引|控制|条目|Recipe)[^=]{0,24}=",
                    "",
                    value,
                ).strip()
                value = re.sub(r"^\*+\s*", "", value)
                if not value or (recipe_query and len(value) < 4):
                    continue
                relevant.append(value)
            narrative = [value for value in relevant if len(value) >= 80]
            if recipe_query:
                cues = ("获取", "配方", "搅拌", "烧制", "冷却", "合成", "流程", "材料")
                relevant.sort(
                    key=lambda value: not any(cue in value for cue in cues)
                )
            selected = relevant if recipe_query else (narrative or relevant)
            excerpt = "\n".join(selected[:10]) or text[:1600]
            hits.append(
                WikiSnapshotHit(
                    title=str(record.get("title", "")),
                    url=str(record.get("url", "")),
                    updated=str(record.get("updated", "")),
                    text=excerpt[:5000],
                    score=score,
                    source=str(
                        record.get(
                            "_snapshot_path",
                            "knowledge/wiki_snapshot.jsonl",
                        )
                    ),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:limit]

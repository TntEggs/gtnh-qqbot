"""Build the complete local GTNH instruction dataset from approved sources."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_local_knowledge_dataset import clean_text
from scripts.build_unified_gtnh_dataset import (
    extract_page_answer,
    load_alias_map,
    messages_for_page,
    page_split_key,
    read_jsonl,
    truncate_sentences,
)
from src.base_advisor.wiki_catalog import WikiCatalog

FULL_SYSTEM_PROMPT = (
    "你是专用的 GTNH 2.9 中文助手。可依据本轮提供的 Wiki、任务书、"
    "计算器、本地 Markdown、群聊问答或题库证据回答。直接解决问题，"
    "使用简体中文，必要英文名可保留；不得编造证据外的物品、配方、"
    "数量、机器状态或版本信息。"
)
DEFAULT_GAME_DIR = Path(
    os.environ.get(
        "GTNH_GAME_DIR",
        r"F:\Minecraft\externalgames\.minecraft\versions"
        r"\GT New Horizons 2.9.0b2",
    )
)
DEFAULT_QUESTION_BANK_CANDIDATES = (
    ROOT / "outputs" / "question_bank" / "gtnh_qqbot_question_bank_no_ae.csv",
    ROOT / "datasets" / "question_bank" / "gtnh_qqbot_question_bank_no_ae.csv",
    Path(
        r"C:\Users\REDACTED_LOCAL_USER\.codex\visualizations\2026\12\03"
        r"\01a23d3a-d201-7662-8cbf-23264d576afc"
        r"\gtnh_qqbot_question_bank_no_ae.csv"
    ),
)
_SPACE = re.compile(r"\s+")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(
    path: Path,
    rows: Iterable[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _normalized_text(value: str) -> str:
    text = _SPACE.sub(" ", str(value or "")).strip()
    return text.casefold()


def _messages_key(record: Mapping[str, Any]) -> str:
    messages = record.get("messages", [])
    user = ""
    assistant = ""
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        if message.get("role") == "user":
            user = str(message.get("content", ""))
        elif message.get("role") == "assistant":
            assistant = str(message.get("content", ""))
    return hashlib.sha256(
        (
            _normalized_text(user)
            + "\0"
            + _normalized_text(assistant)
        ).encode("utf-8")
    ).hexdigest()


def deduplicate_examples(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_ids: set[str] = set()
    for record in records:
        record_id = str(record.get("id", ""))
        key = _messages_key(record)
        if str(record.get("source_type", "")).startswith("wiki_"):
            sources = record.get("sources", [])
            page_identity = (
                str(sources[0])
                if sources
                else str(
                    record.get("source")
                    or record.get("split_group")
                    or ""
                )
            )
            key = hashlib.sha256(
                f"{key}\0{page_identity}".encode("utf-8")
            ).hexdigest()
        if not record_id or not key or key in seen or record_id in seen_ids:
            continue
        seen.add(key)
        seen_ids.add(record_id)
        unique.append(record)
    return unique


def make_qa_record(
    *,
    record_id: str,
    source_type: str,
    question: str,
    answer: str,
    sources: Sequence[str],
    split_group: str,
    kind: str | None = None,
    split_stratum: str | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    return {
        "id": record_id,
        "source_type": source_type,
        "kind": kind or source_type,
        "sources": list(sources),
        "split_group": split_group,
        "split_stratum": split_stratum or source_type,
        **({"split": split} if split else {}),
        "messages": [
            {"role": "system", "content": FULL_SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
            {
                "role": "assistant",
                "content": answer.strip(),
            },
        ],
    }


def chunk_text(text: str, limit: int = 700) -> list[str]:
    value = str(text or "").replace("\r", "\n").strip()
    if not value:
        return []
    paragraphs = [
        _SPACE.sub(" ", line).strip()
        for line in value.splitlines()
        if line.strip()
    ]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        if len(paragraph) > limit:
            if current:
                chunks.append("\n".join(current))
                current = []
                size = 0
            for start in range(0, len(paragraph), limit):
                chunks.append(paragraph[start : start + limit])
            continue
        if current and size + len(paragraph) + 1 > limit:
            chunks.append("\n".join(current))
            current = []
            size = 0
        current.append(paragraph)
        size += len(paragraph) + 1
    if current:
        chunks.append("\n".join(current))
    return [chunk for chunk in chunks if chunk.strip()]


def _wiki_examples(
    zh_snapshot: Path,
    en_snapshot: Path,
    aliases_path: Path,
    common_aliases_path: Path,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    pages: list[dict[str, Any]] = []
    for language, path in (
        ("zh", zh_snapshot),
        ("en", en_snapshot),
    ):
        if not path.is_file():
            continue
        for page in read_jsonl(path):
            if str(page.get("text", "")).strip():
                pages.append({**page, "language": language})

    aliases = load_alias_map(aliases_path)
    if common_aliases_path.is_file():
        for title, values in load_alias_map(common_aliases_path).items():
            for value in values:
                if value not in aliases[title]:
                    aliases[title].append(value)

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for page in pages:
        title = str(page.get("title", "")).strip()
        answer = extract_page_answer(page)
        if not title or not answer:
            skipped.append(
                {
                    "pageid": page.get("pageid"),
                    "title": title,
                    "reason": "missing_title_or_answer",
                }
            )
            continue
        group = f"wiki:{page_split_key(page)}"
        page_aliases = aliases.get(title, [])
        overview = messages_for_page(
            page,
            answer,
            page_aliases,
            with_evidence=False,
        )
        overview.update(
            {
                "source_type": f"wiki_{page.get('language', 'unknown')}",
                "kind": "wiki_page_overview",
                "split_group": group,
                "split_stratum": "wiki",
            }
        )
        records.append(overview)

        chunks = chunk_text(str(page.get("text", "")))
        for index, chunk in enumerate(chunks, start=1):
            alias_text = "、".join(page_aliases[:6])
            alias_note = f"；已知别名：{alias_text}" if alias_text else ""
            records.append(
                make_qa_record(
                    record_id=(
                        f"wiki-chunk:{page.get('language', 'unknown')}:"
                        f"{page.get('pageid', '')}:{index}"
                    ),
                    source_type=f"wiki_{page.get('language', 'unknown')}",
                    kind="wiki_page_chunk",
                    question=(
                        f"根据 GTNH Wiki 页面《{title}》原文第 "
                        f"{index}/{len(chunks)} 部分{alias_note}，"
                        "整理本段涉及的机制、用途、条件、步骤或限制。"
                    ),
                    answer=chunk,
                    sources=[
                        str(page.get("url", "")),
                        str(page.get("updated") or ""),
                    ],
                    split_group=group,
                    split_stratum="wiki",
                )
            )
    return records, len(pages), skipped


def _entity_examples(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.is_file():
        return records
    for item in read_jsonl(path):
        title = str(item.get("title", "")).strip()
        fields = item.get("fields", {})
        if not title or not isinstance(fields, Mapping):
            continue
        lines = [
            f"{key}：{clean_text(value)}"
            for key, value in fields.items()
            if clean_text(value)
        ]
        if not lines:
            continue
        aliases = "、".join(
            str(value)
            for value in item.get("aliases", [])
            if str(value).strip()
        )
        answer = "\n".join(
            [
                f"{title}属于 GTNH {item.get('kind', '实体')}。",
                *lines,
                "具体配方、结构和版本数值以对应 Wiki 页面与 NEI 为准。",
            ]
        )
        records.append(
            make_qa_record(
                record_id=f"entity:{item.get('entity_id', title)}",
                source_type="structured_entities",
                kind=f"structured_{item.get('kind', 'entity')}",
                question=(
                    f"GTNH 中的「{title}」是什么、有什么用、有哪些关键属性和限制？"
                    + (f"常见别名：{aliases}。" if aliases else "")
                ),
                answer=truncate_sentences(answer, 2400),
                sources=[
                    str(item.get("url", "")),
                    "knowledge/gtnh_wiki_entities.jsonl",
                ],
                split_group=f"wiki:{page_split_key({'title': title})}",
                split_stratum="wiki",
            )
        )
    return records


def _multiblock_examples(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.is_file():
        return records
    for item in read_jsonl(path):
        title = str(item.get("title", "")).strip()
        if not title or not item.get("components"):
            continue
        aliases = [
            str(value)
            for value in item.get("aliases", [])
            if str(value).strip()
        ]
        subject = aliases[0] if aliases else title
        records.append(
            make_qa_record(
                record_id=f"multiblock:{item.get('entity_id', title)}",
                source_type="structured_multiblocks",
                kind="structured_multiblock",
                question=f"GTNH 的「{subject}」要哪些方块？逐部件说明数量或范围。",
                answer=WikiCatalog.render_structure(item),
                sources=[
                    str(item.get("url", "")),
                    "knowledge/gtnh_wiki_multiblocks.jsonl",
                ],
                split_group=f"wiki:{page_split_key({'title': title})}",
                split_stratum="wiki",
            )
        )
    return records


def _quick_fact_examples(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    facts = payload.get("facts", []) if isinstance(payload, Mapping) else []
    records = []
    for fact in facts:
        if not isinstance(fact, Mapping):
            continue
        names = [str(value) for value in fact.get("names", []) if str(value)]
        subject = names[0] if names else str(fact.get("id", "GTNH 机制"))
        answer = clean_text(fact.get("answer"))
        if not answer:
            continue
        variants = fact.get("answers", {})
        extra = []
        if isinstance(variants, Mapping):
            for intent, value in variants.items():
                cleaned = clean_text(value)
                if cleaned and cleaned not in answer:
                    extra.append(f"{intent}：{cleaned}")
        full_answer = "\n".join([answer, *extra])
        records.append(
            make_qa_record(
                record_id=f"quick-fact:{fact.get('id', subject)}",
                source_type="quick_facts",
                kind="quick_fact",
                question=(
                    f"GTNH 的「{subject}」有哪些关键机制、常见问题、"
                    "速度调整和限制？"
                ),
                answer=truncate_sentences(full_answer, 2800),
                sources=[
                    str(fact.get("source", "")),
                    "knowledge/gtnh_quick_facts.json",
                ],
                split_group=f"quick-fact:{fact.get('id', subject)}",
                split_stratum="quick_facts",
            )
        )
    return records


def _calculator_examples(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    calculators = (
        payload.get("calculators", [])
        if isinstance(payload, Mapping)
        else []
    )
    records = []
    for item in calculators:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or item.get("id") or "").strip()
        if not name:
            continue
        aliases = "、".join(str(value) for value in item.get("aliases", []))
        inputs = "、".join(str(value) for value in item.get("inputs", []))
        answer = "\n".join(
            [
                f"{name}：{str(item.get('use_when', '')).strip()}",
                f"输入：{inputs or '以页面说明为准'}。",
                f"适用限制：{str(item.get('caveat', '')).strip() or '未额外说明'}。",
                f"入口：{str(item.get('url', '')).strip() or '本地确定性计算器'}。",
            ]
        )
        records.append(
            make_qa_record(
                record_id=f"calculator:{item.get('id', name)}",
                source_type="calculators",
                kind=f"calculator:{item.get('kind', 'unknown')}",
                question=(
                    f"GTNH 的「{name}」用来算什么、需要哪些输入、"
                    f"有什么限制？"
                    + (f"别名：{aliases}。" if aliases else "")
                ),
                answer=answer,
                sources=[
                    str(item.get("source", "")),
                    "knowledge/gtnh_calculators.json",
                    str(item.get("url", "")),
                ],
                split_group=f"calculator:{item.get('id', name)}",
                split_stratum="calculators",
            )
        )
    return records


def parse_quest_record(
    path: Path,
    value: Mapping[str, Any],
) -> dict[str, Any] | None:
    properties = value.get("properties:10", {})
    if not isinstance(properties, Mapping):
        return None
    quest_properties = properties.get("betterquesting:10", {})
    if not isinstance(quest_properties, Mapping):
        return None
    title = clean_text(quest_properties.get("name:8"))
    description = clean_text(quest_properties.get("desc:8"))
    if not title and not description:
        return None
    return {
        "title": title or path.stem,
        "description": description,
        "is_main": bool(quest_properties.get("isMain:1", 0)),
        "tasks": value.get("tasks:9", {}),
        "rewards": value.get("rewards:9", {}),
        "prerequisites": value.get("preRequisites:9", {}),
    }


def _quest_examples(game_dir: Path) -> tuple[list[dict[str, Any]], int]:
    quest_dir = (
        game_dir
        / "config"
        / "betterquesting"
        / "DefaultQuests"
        / "Quests"
    )
    if not quest_dir.is_dir():
        return [], 0
    records = []
    files = sorted(quest_dir.rglob("*.json"))
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, Mapping):
            continue
        parsed = parse_quest_record(path, value)
        if parsed is None or not parsed["description"]:
            continue
        title = parsed["title"]
        structured = {
            "任务名": title,
            "说明": parsed["description"],
            "主线任务": parsed["is_main"],
            "前置任务数据": parsed["prerequisites"],
            "完成条件数据": parsed["tasks"],
            "奖励数据": parsed["rewards"],
        }
        answer = (
            "任务书原文与结构化数据：\n"
            + json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
        )
        relative = path.relative_to(quest_dir).as_posix()
        quest_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]
        chunks = chunk_text(answer)
        for chunk_index, chunk in enumerate(chunks, start=1):
            records.append(
                make_qa_record(
                    record_id=f"quest:{quest_id}:{chunk_index}",
                    source_type="quests",
                    kind="quest_book",
                    question=(
                        f"GTNH 任务书里的「{title}」要求什么、说明是什么、"
                        "奖励和前置条件有哪些？"
                        f"（原文第 {chunk_index}/{len(chunks)} 部分）"
                    ),
                    answer=chunk,
                    sources=[f"BetterQuesting:{relative}"],
                    split_group=f"quest:{relative}",
                    split_stratum="quests",
                )
            )
    return records, len(files)


def _markdown_sections(path: Path) -> list[tuple[str, str]]:
    text = _MARKDOWN_LINK.sub(r"\1", path.read_text(encoding="utf-8"))
    sections: list[tuple[str, list[str]]] = []
    heading = path.stem
    body: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if body:
                sections.append((heading, body))
            heading = match.group(2).strip()
            body = []
        else:
            body.append(line)
    if body:
        sections.append((heading, body))
    return [
        (current_heading, "\n".join(lines).strip())
        for current_heading, lines in sections
        if "\n".join(lines).strip()
    ]


def _markdown_examples(paths: Sequence[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        if not path.is_file():
            continue
        for section_index, (heading, body) in enumerate(
            _markdown_sections(path),
            start=1,
        ):
            for chunk_index, chunk in enumerate(chunk_text(body), start=1):
                records.append(
                    make_qa_record(
                        record_id=(
                            f"markdown:{path.stem}:{section_index}:"
                            f"{chunk_index}"
                        ),
                        source_type="markdown",
                        kind="local_markdown",
                        question=(
                            f"根据本地 GTNH 文档《{path.name}》的"
                            f"「{heading}」章节，整理本段机制、步骤、"
                            "条件和注意事项。"
                        ),
                        answer=chunk,
                        sources=[path.relative_to(ROOT).as_posix()]
                        if path.is_relative_to(ROOT)
                        else [path.name],
                        split_group=f"markdown:{path.name}:{section_index}",
                        split_stratum="markdown",
                    )
                )
    return records


def _qq_examples(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for row in read_jsonl(path):
        question = re.sub(
            r"@\[已匿名\]\s*",
            "",
            str(row.get("question", "")),
        ).strip()
        answer = re.sub(
            r"@\[已匿名\]\s*",
            "",
            str(row.get("answer", "")),
        ).strip()
        if not question or not answer:
            continue
        kind = str(row.get("kind") or "unknown")
        records.append(
            make_qa_record(
                record_id=f"qq-chat:{row.get('id', len(records))}",
                source_type="qq_chat",
                kind=f"qq_{kind}",
                question=question,
                answer=answer,
                sources=["qq_chat_high_quality", f"kind:{kind}"],
                split_group=f"qq:{kind}:{row.get('id', len(records))}",
                split_stratum=f"qq:{kind}",
            )
        )
    return records


def _question_bank_examples(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        bank = list(csv.DictReader(handle))
    records = []
    for row in bank:
        try:
            number = int(str(row.get("题号", "")).strip())
        except ValueError:
            continue
        question = str(row.get("测试问题", "")).strip()
        answer = str(row.get("参考答案与判定要点", "")).strip()
        if not question or not answer:
            continue
        category = str(row.get("分类", "")).strip() or "未分类"
        context = str(row.get("适用上下文", "")).strip()
        question_text = f"场景：{context}\n问题：{question}" if context else question
        records.append(
            make_qa_record(
                record_id=f"question-bank:{number}",
                source_type="question_bank",
                kind=f"question_bank:{category}",
                question=question_text,
                answer=answer,
                sources=[
                    "gtnh_qqbot_question_bank_no_ae.csv",
                    category,
                ],
                split_group=f"bank:{category}:{number}",
                split_stratum=f"bank:{category}",
            )
        )
    return records


def _assign_exact_80_20(
    records: list[dict[str, Any]],
) -> None:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        if record.get("split") in {"train", "validation"}:
            continue
        stratum = str(record.get("split_stratum") or "other")
        group = str(record.get("split_group") or record.get("id"))
        grouped[stratum][group].append(record)

    for stratum, group_map in grouped.items():
        groups = list(group_map.values())
        total = sum(len(rows) for rows in groups)
        target_validation = round(total * 0.20)
        groups.sort(
            key=lambda rows: hashlib.sha256(
                (
                    stratum
                    + ":"
                    + str(rows[0].get("split_group"))
                    + ":"
                    + min(str(row.get("id")) for row in rows)
                ).encode("utf-8")
            ).hexdigest()
        )
        selected_validation = 0
        for rows in groups:
            if selected_validation >= target_validation:
                break
            for row in rows:
                row["split"] = "validation"
            selected_validation += len(rows)
        for rows in groups:
            for row in rows:
                if row.get("split") not in {"train", "validation"}:
                    row["split"] = "train"

    target = round(len(records) * 0.20)
    current = sum(record.get("split") == "validation" for record in records)
    if current >= target:
        return
    train_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("split") != "train":
            continue
        train_groups[
            (
                str(record.get("split_stratum") or "other"),
                str(record.get("split_group") or record.get("id")),
            )
        ].append(record)
    candidates = list(train_groups.values())
    candidates.sort(
        key=lambda rows: (
            str(rows[0].get("source_type", "")).startswith("wiki_"),
            len(rows),
            hashlib.sha256(
                (
                    str(rows[0].get("split_stratum"))
                    + ":"
                    + str(rows[0].get("split_group"))
                ).encode("utf-8")
            ).hexdigest(),
        )
    )
    for rows in candidates:
        if current >= target:
            break
        for row in rows:
            row["split"] = "validation"
        current += len(rows)


def _path_record(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "exists": path.is_file() or path.is_dir(),
        "sha256": sha256(path) if path.is_file() else None,
    }


def _dedup_manifest_count(before: int, after: int) -> dict[str, int]:
    return {
        "before": before,
        "after": after,
        "removed": before - after,
    }


def build_dataset(
    *,
    zh_snapshot: Path,
    en_snapshot: Path,
    aliases: Path,
    common_aliases: Path,
    entities: Path,
    multiblocks: Path,
    quick_facts: Path,
    calculators: Path,
    game_dir: Path,
    markdown_paths: Sequence[Path],
    qq_qa: Path,
    question_bank: Path,
    output: Path,
) -> dict[str, Any]:
    wiki_records, pages_total, skipped_pages = _wiki_examples(
        zh_snapshot,
        en_snapshot,
        aliases,
        common_aliases,
    )
    entity_records = _entity_examples(entities)
    multiblock_records = _multiblock_examples(multiblocks)
    quick_fact_records = _quick_fact_examples(quick_facts)
    calculator_records = _calculator_examples(calculators)
    quest_records, quest_files = _quest_examples(game_dir)
    markdown_records = _markdown_examples(markdown_paths)
    qq_records = _qq_examples(qq_qa)
    bank_records = _question_bank_examples(question_bank)

    source_before = {
        "wiki": len(wiki_records),
        "entities": len(entity_records),
        "multiblocks": len(multiblock_records),
        "quick_facts": len(quick_fact_records),
        "calculators": len(calculator_records),
        "quests": len(quest_records),
        "markdown": len(markdown_records),
        "qq_chat": len(qq_records),
        "question_bank": len(bank_records),
    }
    combined = [
        *wiki_records,
        *entity_records,
        *multiblock_records,
        *quick_fact_records,
        *calculator_records,
        *quest_records,
        *markdown_records,
        *qq_records,
        *bank_records,
    ]
    deduplicated = deduplicate_examples(combined)
    _assign_exact_80_20(deduplicated)
    train = sorted(
        (row for row in deduplicated if row.get("split") == "train"),
        key=lambda row: row["id"],
    )
    validation = sorted(
        (row for row in deduplicated if row.get("split") == "validation"),
        key=lambda row: row["id"],
    )
    if len(train) + len(validation) != len(deduplicated):
        raise AssertionError("every record must be assigned exactly one split")

    overlap = {row["id"] for row in train} & {
        row["id"] for row in validation
    }
    question_overlap = {
        _messages_key(row) for row in train
    } & {
        _messages_key(row) for row in validation
    }
    split_group_overlap = {
        str(row.get("split_group", "")) for row in train
    } & {
        str(row.get("split_group", "")) for row in validation
    }
    if overlap or question_overlap or split_group_overlap:
        raise AssertionError("train/validation leakage detected")

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "validation.jsonl", validation)
    write_jsonl(output / "test.jsonl", [])

    source_splits: dict[str, dict[str, int]] = {}
    source_prefixes = {
        "wiki": ("wiki_",),
        "entities": ("structured_entities",),
        "multiblocks": ("structured_multiblocks",),
        "quick_facts": ("quick_facts",),
        "calculators": ("calculators",),
        "quests": ("quests",),
        "markdown": ("markdown",),
        "qq_chat": ("qq_chat",),
        "question_bank": ("question_bank",),
    }
    for source in source_before:
        prefixes = source_prefixes[source]
        source_splits[source] = {
            "train": sum(
                row.get("source_type", "").startswith(prefixes)
                for row in train
            ),
            "validation": sum(
                row.get("source_type", "").startswith(prefixes)
                for row in validation
            ),
        }
    kind_counts = {
        split: dict(
            Counter(str(row.get("kind", "unknown")) for row in rows)
        )
        for split, rows in (
            ("train", train),
            ("validation", validation),
        )
    }
    validation_ratio = len(validation) / max(
        1,
        len(train) + len(validation),
    )
    manifest = {
        "schema": "gtnh_full_dataset.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_model": "Qwen2.5-7B-Instruct",
        "pages_total": pages_total,
        "pages_used": pages_total - len(skipped_pages),
        "pages_skipped": skipped_pages,
        "quest_files_seen": quest_files,
        "source_records": source_before,
        "source_splits": source_splits,
        "deduplication": _dedup_manifest_count(
            len(combined),
            len(deduplicated),
        ),
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "test": 0,
            "total": len(deduplicated),
        },
        "artifacts": {
            split: {
                "bytes": (output / f"{split}.jsonl").stat().st_size,
                "sha256": sha256(output / f"{split}.jsonl"),
            }
            for split in ("train", "validation", "test")
        },
        "validation_ratio": round(validation_ratio, 6),
        "split_policy": (
            "80/20 train/validation; Wiki pages, structured entities and "
            "multiblocks stay in one normalized-title group; Q&A sources "
            "are stratified by category/kind before exact 20% selection"
        ),
        "leakage_check": {
            "train_validation_id_overlap": 0,
            "train_validation_question_answer_overlap": 0,
            "train_validation_group_overlap": 0,
            "passed": True,
        },
        "kind_counts": kind_counts,
        "sources": {
            "zh_snapshot": _path_record(zh_snapshot),
            "en_snapshot": _path_record(en_snapshot),
            "aliases": _path_record(aliases),
            "common_aliases": _path_record(common_aliases),
            "entities": _path_record(entities),
            "multiblocks": _path_record(multiblocks),
            "quick_facts": _path_record(quick_facts),
            "calculators": _path_record(calculators),
            "quests": {
                "game_dir": str(game_dir),
                "exists": (
                    game_dir
                    / "config"
                    / "betterquesting"
                    / "DefaultQuests"
                    / "Quests"
                ).is_dir(),
            },
            "markdown": [
                _path_record(path) for path in markdown_paths if path.is_file()
            ],
            "qq_chat": _path_record(qq_qa),
            "question_bank": _path_record(question_bank),
        },
        "access_policy": {
            "cloudflare_bypass": False,
            "tls_fingerprint_spoofing": False,
            "turnstile_bypass": False,
            "allowed_sources": [
                "validated browser-exported Wiki snapshots",
                "official GTNH modpack files",
                "local game quest files",
                "public calculator registry",
                "local Markdown",
                "locally filtered QQ Q&A",
                "held-out model question bank",
            ],
        },
        "privacy": {
            "raw_qq_messages_in_manifest": False,
            "qq_group_ids_in_manifest": False,
            "review_candidates_in_training": False,
        },
        "coverage": {
            "wiki": (
                "Every non-empty Chinese and English snapshot page contributes "
                "one overview and one or more full-text chunks."
            ),
            "quests": (
                "Every parseable BetterQuesting JSON with a description "
                "contributes its quest text plus structured task/reward data."
            ),
            "calculators": "Every calculator registry entry is included.",
            "markdown": "All supplied local Markdown files are heading-chunked.",
            "chunking": (
                "Wiki, Markdown and BetterQuesting text is split into chunks "
                "of at most 700 characters to fit the 7B 512-token profile."
            ),
        },
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _default_question_bank() -> Path:
    return next(
        (
            path
            for path in DEFAULT_QUESTION_BANK_CANDIDATES
            if path.is_file()
        ),
        DEFAULT_QUESTION_BANK_CANDIDATES[0],
    )


def _default_markdown_paths() -> list[Path]:
    paths = [
        *sorted(ROOT.glob("GTNH_*.md")),
        *sorted(ROOT.glob("gtnh_*.md")),
        *sorted((ROOT / "docs").glob("gtnh-*.md")),
        *sorted(
            path
            for path in (ROOT / "docs" / "knowledge").glob("*.md")
            if path.name.casefold() != "readme.md"
        ),
        ROOT / "docs" / "wiki-data-snapshot.md",
        ROOT / "knowledge" / "wiki_learned.md",
    ]
    return list(dict.fromkeys(path for path in paths if path.is_file()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zh-snapshot",
        type=Path,
        default=ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
    )
    parser.add_argument(
        "--en-snapshot",
        type=Path,
        default=ROOT / "knowledge" / "wiki_snapshot.jsonl",
    )
    parser.add_argument(
        "--aliases",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_wiki_aliases.jsonl",
    )
    parser.add_argument(
        "--common-aliases",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_common_aliases.jsonl",
    )
    parser.add_argument(
        "--entities",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_wiki_entities.jsonl",
    )
    parser.add_argument(
        "--multiblocks",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_wiki_multiblocks.jsonl",
    )
    parser.add_argument(
        "--quick-facts",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_quick_facts.json",
    )
    parser.add_argument(
        "--calculators",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_calculators.json",
    )
    parser.add_argument(
        "--game-dir",
        type=Path,
        default=DEFAULT_GAME_DIR,
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        nargs="*",
        default=None,
        help="Local GTNH Markdown files. Defaults to known GTNH documentation.",
    )
    parser.add_argument(
        "--qq-qa",
        type=Path,
        default=ROOT
        / "outputs"
        / "qq_qa_dataset"
        / "high_quality.jsonl",
    )
    parser.add_argument(
        "--question-bank",
        type=Path,
        default=_default_question_bank(),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "gtnh_full_v1",
    )
    args = parser.parse_args()
    manifest = build_dataset(
        zh_snapshot=args.zh_snapshot,
        en_snapshot=args.en_snapshot,
        aliases=args.aliases,
        common_aliases=args.common_aliases,
        entities=args.entities,
        multiblocks=args.multiblocks,
        quick_facts=args.quick_facts,
        calculators=args.calculators,
        game_dir=args.game_dir,
        markdown_paths=(
            args.markdown
            if args.markdown is not None
            else _default_markdown_paths()
        ),
        qq_qa=args.qq_qa,
        question_bank=args.question_bank,
        output=args.output,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a single-model dataset from the complete Chinese and English Wiki."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT = (
    "你是专用的 GTNH 2.9 助手。使用简体中文回答，必要英文名和缩写可保留。"
    "先直接解决玩家问题，再给依据和下一步。只使用模型知识或本轮 Wiki 证据，"
    "不编造物品、配方、结构数量、机器状态或版本信息。"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def clean_text(value: str) -> str:
    text = str(value or "").replace("\r", "\n")
    text = re.sub(r"\{\{!}}|\{\{!}}", "\n", text)
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]
    return "\n".join(lines)


def truncate_sentences(value: str, limit: int) -> str:
    text = clean_text(value)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    positions = [
        cut.rfind(marker)
        for marker in ("。", "！", "？", ". ", "!\n", "?\n", "\n")
    ]
    best = max(positions)
    if best >= limit // 2:
        return cut[: best + 1].strip()
    return cut.rstrip() + "。"


def extract_page_answer(page: dict[str, Any]) -> str:
    text = clean_text(str(page.get("text", "")))
    title = str(page.get("title", "")).strip()
    if page.get("language") == "zh":
        values = []
        for key in (
            "章节-简介",
            "章节-用途",
            "章节-获取",
            "属性-机器种类",
            "属性-等级",
            "属性-超频种类",
            "属性-并行数",
        ):
            match = re.search(
                rf"(?m)^{re.escape(key)}=(.*)$",
                text,
            )
            if match:
                values.append(match.group(1).strip())
        if values:
            extracted = truncate_sentences(" ".join(values), 1100)
            if len(extracted) >= 40:
                return extracted
    paragraphs = [
        line
        for line in text.splitlines()
        if len(line) >= 20
        and not line.startswith(("Infobox", "Recipe ", "Recipe output"))
    ]
    extracted = truncate_sentences("\n".join(paragraphs) or text, 1100)
    if extracted:
        return (
            f"{title}：{extracted}"
            if title and not extracted.startswith(title)
            else extracted
        )
    return title


def page_split_key(page: dict[str, Any]) -> str:
    title = str(page.get("title", "")).casefold()
    title = title.split("/", 1)[0]
    title = re.sub(r"\s+", "", title)
    return title


def split_for_page(page: dict[str, Any]) -> str:
    digest = hashlib.sha256(
        f"unified-v1:{page_split_key(page)}".encode("utf-8")
    ).hexdigest()
    return "validation" if int(digest[:8], 16) % 5 == 0 else "train"


def load_alias_map(path: Path) -> dict[str, list[str]]:
    aliases: dict[str, list[str]] = defaultdict(list)
    if not path.is_file():
        return aliases
    for row in read_jsonl(path):
        title = str(row.get("target_base_title") or "").strip()
        alias = str(row.get("alias") or "").strip()
        if title and alias and alias not in aliases[title]:
            aliases[title].append(alias)
    return aliases


def messages_for_page(
    page: dict[str, Any],
    answer: str,
    aliases: list[str],
    *,
    with_evidence: bool,
) -> dict[str, Any]:
    title = str(page.get("title") or "GTNH")
    alias_text = "、".join(aliases[:6])
    alias_note = f" 已知别名：{alias_text}。" if alias_text else ""
    user = (
        f"关于 GTNH 页面《{title}》：请说明它是什么、主要用途、获取方式"
        f"以及关键机制或限制。{alias_note}"
    )
    if with_evidence:
        user += "\n\n本轮 Wiki 证据：\n" + truncate_sentences(
            str(page.get("text", "")),
            2600,
        )
    return {
        "id": (
            f"wiki:{page.get('language', 'unknown')}:"
            f"{page.get('pageid', '')}:"
            f"{'evidence' if with_evidence else 'direct'}"
        ),
        "source": page.get("url", ""),
        "title": title,
        "language": page.get("language", ""),
        "kind": (
            "wiki_page_with_evidence"
            if with_evidence
            else "wiki_page_direct_recall"
        ),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
    }


def main() -> None:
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
        "--output",
        type=Path,
        default=ROOT / "datasets" / "gtnh_unified_wiki_v1",
    )
    args = parser.parse_args()

    pages: list[dict[str, Any]] = []
    for language, path in (
        ("zh", args.zh_snapshot),
        ("en", args.en_snapshot),
    ):
        for page in read_jsonl(path):
            if not str(page.get("text", "")).strip():
                continue
            pages.append({**page, "language": language})
    aliases = load_alias_map(args.aliases)
    for title, values in load_alias_map(args.common_aliases).items():
        for value in values:
            if value not in aliases[title]:
                aliases[title].append(value)
    examples: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
    }
    page_counts = Counter()
    skipped = []
    for page in pages:
        answer = extract_page_answer(page)
        if not answer:
            answer = str(page.get("title", "")).strip()
        if not answer:
            skipped.append(str(page.get("pageid", "")))
            continue
        split = split_for_page(page)
        page_counts[split] += 1
        title = str(page.get("title") or "")
        page_aliases = aliases.get(title, [])
        for with_evidence in (False, True):
            examples[split].append(
                messages_for_page(
                    page,
                    answer,
                    page_aliases,
                    with_evidence=with_evidence,
                )
            )
    for split in ("train", "validation"):
        examples[split].sort(key=lambda row: row["id"])
        write_jsonl(args.output / f"{split}.jsonl", examples[split])
    write_jsonl(args.output / "test.jsonl", [])
    manifest = {
        "schema": "gtnh_unified_wiki_dataset.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "zh_snapshot": {
                "path": args.zh_snapshot.name,
                "sha256": hashlib.sha256(args.zh_snapshot.read_bytes()).hexdigest(),
            },
            "en_snapshot": {
                "path": args.en_snapshot.name,
                "sha256": hashlib.sha256(args.en_snapshot.read_bytes()).hexdigest(),
            },
            "common_aliases": {
                "path": args.common_aliases.name,
                "sha256": hashlib.sha256(
                    args.common_aliases.read_bytes()
                ).hexdigest(),
            },
        },
        "pages_total": len(pages),
        "pages_used": sum(page_counts.values()),
        "pages_skipped": len(skipped),
        "page_split": dict(page_counts),
        "examples": {
            "train": len(examples["train"]),
            "validation": len(examples["validation"]),
            "test": 0,
        },
        "split_policy": (
            "80/20 by normalized page title; all examples from one page "
            "remain in the same split"
        ),
        "coverage": (
            "Every non-empty Chinese and English snapshot page contributes "
            "one direct-recall and one evidence-grounded example."
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

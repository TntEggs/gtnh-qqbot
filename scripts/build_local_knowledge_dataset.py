"""Build a fresh GTNH knowledge-QA dataset from local game and Wiki data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
_FORMAT = re.compile(r"§[0-9A-FK-OR]", re.I)
_SPACE = re.compile(r"\s+")
_PLACEHOLDER = re.compile(r"%[0-9$sdf]|\{[^{}]*\}")

SYSTEM_PROMPT = """你是 GTNH 2.9 客观知识问答模型。优先依据 GTNH 2.9 本地任务书、中英文 Wiki 和本地化数据回答。禁止扫描个人 AE 库存。资料不足时明确说不知道，禁止编造配方数量、结构数量或电压。最终答案使用简体中文，必要专有名词可保留英文。输出 JSON：answer、sources、diagnosis、priority_action、next_checks、do_not_do。"""


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = _FORMAT.sub("", value).replace("\\n", "\n")
    value = value.replace("\\u0027", "'")
    return _SPACE.sub(" ", value).strip()


def record(
    identifier: str,
    question: str,
    answer: str,
    *,
    sources: list[str],
    kind: str,
) -> dict[str, Any]:
    payload = {
        "answer": answer,
        "sources": sources,
        "diagnosis": {
            "stage_hint": "knowledge",
            "summary": answer,
            "confidence": 0.9,
        },
        "top_bottleneck": {
            "category": kind,
            "evidence": sources,
            "missing_services": [],
        },
        "priority_action": {
            "action": "直接使用知识结论回答。",
            "why": "这是 GTNH 客观知识问题。",
            "material_gaps": [],
            "fallback": "证据不足时以 NEI 或对应版本 Wiki 复核。",
        },
        "next_checks": [],
        "do_not_do": ["不要扫描 AE", "不要编造未提供的数值"],
    }
    return {
        "id": identifier,
        "kind": kind,
        "sources": sources,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {
                "role": "assistant",
                "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def stable_id(prefix: str, value: str) -> str:
    return prefix + hashlib.sha256(value.encode("utf-8")).hexdigest()[:18]


def load_existing(path: Path) -> list[dict[str, Any]]:
    rows = []
    for split in ("train", "validation", "test"):
        file = path / f"{split}.jsonl"
        if not file.is_file():
            continue
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("messages"):
                    rows.append(row)
    return rows


def quest_rows(game_dir: Path, limit: int) -> list[dict[str, Any]]:
    quest_dir = game_dir / "config" / "betterquesting" / "DefaultQuests" / "Quests"
    if not quest_dir.is_dir():
        return []
    rows = []
    files = sorted(quest_dir.rglob("*.json"))
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            props = value.get("properties:10", {}).get("betterquesting:10", {})
            name = clean_text(props.get("name:8"))
            desc = clean_text(props.get("desc:8"))
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if not name or len(desc) < 30:
            continue
        answer = f"{name}：{desc}"
        rows.append(
            record(
                stable_id("quest_", f"{name}\0{desc}"),
                f"GTNH 任务书里的「{name}」讲了什么？",
                answer[:1600],
                sources=[f"BetterQuesting:{name}"],
                kind="quest_knowledge",
            )
        )
        if len(rows) >= limit:
            break
    return rows


def localization_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        en = clean_text(item.get("en"))
        zh = clean_text(item.get("zh"))
        if (
            not en
            or not zh
            or len(en) > 80
            or len(zh) > 80
            or _PLACEHOLDER.search(en)
            or _PLACEHOLDER.search(zh)
        ):
            continue
        if not re.search(r"[\u4e00-\u9fff]", zh):
            continue
        rows.append(
            record(
                stable_id("loc_", f"{zh}\0{en}"),
                f"GTNH 里的「{zh}」对应什么英文名称？",
                f"「{zh}」对应的英文名称是「{en}」。",
                sources=[str(item.get("source", "GTNH localization"))],
                kind="localization",
            )
        )
        if len(rows) >= limit:
            break
    return rows


def wiki_rows(paths: Iterable[Path], limit: int) -> list[dict[str, Any]]:
    excluded = re.compile(
        r"changelog|version|development|translation|category|guide|legacy|papercraft|"
        r"video|spreadsheet|测试|版本|开发|翻译|分类",
        re.I,
    )
    seen = set()
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            title = clean_text(item.get("title"))
            text = clean_text(item.get("text"))
            if (
                not title
                or title in seen
                or excluded.search(title)
                or len(text) < 120
                or text.lstrip().startswith("#REDIRECT")
            ):
                continue
            seen.add(title)
            rows.append(
                record(
                    stable_id("wiki_", title),
                    f"GTNH Wiki 中「{title}」讲了什么？",
                    text[:1400],
                    sources=[str(item.get("url", "GTNH Wiki"))],
                    kind="wiki_knowledge",
                )
            )
            if len(rows) >= limit:
                return rows
    return rows


def split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    splits = {"train": [], "validation": [], "test": []}
    seen_questions = set()
    for row in rows:
        question = row["messages"][1]["content"]
        if question in seen_questions:
            continue
        seen_questions.add(question)
        bucket = int(hashlib.sha256(row["id"].encode()).hexdigest()[:2], 16) % 10
        split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
        splits[split].append(row)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--existing", type=Path, default=ROOT / "datasets" / "gtnh_knowledge_lora")
    parser.add_argument(
        "--localization",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_localization.jsonl",
    )
    parser.add_argument(
        "--wiki",
        type=Path,
        nargs="+",
        default=[
            ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
            ROOT / "knowledge" / "wiki_snapshot.jsonl",
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "gtnh_knowledge_local_v1",
    )
    parser.add_argument("--max-quests", type=int, default=320)
    parser.add_argument("--max-localization", type=int, default=240)
    parser.add_argument("--max-wiki", type=int, default=260)
    args = parser.parse_args()

    existing = load_existing(args.existing)
    quests = quest_rows(args.game_dir, args.max_quests)
    localization = localization_rows(args.localization, args.max_localization)
    wiki = wiki_rows(args.wiki, args.max_wiki)
    rows = [*existing, *quests, *localization, *wiki]
    splits = split_rows(rows)

    args.output.mkdir(parents=True, exist_ok=True)
    for split, values in splits.items():
        with (args.output / f"{split}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            for row in values:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    manifest = {
        "schema": "gtnh_knowledge_local.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_dir": str(args.game_dir),
        "sources": {
            "existing": len(existing),
            "better_questing": len(quests),
            "localization": len(localization),
            "wiki": len(wiki),
        },
        "splits": {key: len(value) for key, value in splits.items()},
        "total": len(rows),
    }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

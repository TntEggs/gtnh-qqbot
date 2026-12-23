"""Build leakage-safe NLP and knowledge-LoRA datasets from the held-out bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.wiki_catalog import WikiCatalog  # noqa: E402

DEFAULT_BANK = ROOT / "outputs" / "question_bank" / "gtnh_qqbot_question_bank_no_ae.csv"
LABELS = (
    "casual",
    "inventory",
    "mechanics",
    "mixed",
    "planning",
    "process",
    "recipe",
)
SYSTEM_PROMPT = (
    "你是 GTNH 2.9 客观知识助手。使用简体中文直接回答；先给可执行结论，"
    "不扫描 AE，不把静态知识写成玩家当前状态，不编造版本数值。"
    "AI 提醒和参考资料由运行时统一追加。"
)
EVIDENCE_SYSTEM_PROMPT = (
    "你是严谨的 GTNH 机制助手。只依据本轮证据回答，不添加证据外事实。"
    "输出简体中文三行：结论、依据、下一步；不要输出隐藏思考过程。"
    "用户给出的前提必须保留。比较题必须同时涉及两个对象，并说明在什么"
    "条件下选择哪一个。不要逐字复述整段证据，不增加证据未提到的机器状态、"
    "库存、配方数值、过热、损坏或因果关系。"
)


def read_bank(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def assign_nlp_label(row: dict[str, str]) -> str:
    category = row["分类"]
    intent = row["测试意图"]
    question = row["测试问题"]
    text = category + " " + intent + " " + question
    if category == "闲聊":
        return "casual"
    if intent == "话题切换":
        return "casual"
    if re.search(r"(?:太慢|太久|提速|加速|缩短|运行速度)", question):
        return "process"
    if category == "背包与合成":
        if re.search(r"(?:做|制作|扩产|目标产物|大型机器)", question) and re.search(
            r"(?:缺|够|库存|背包|材料)",
            question,
        ):
            return "mixed"
        return "inventory"
    if category == "模拟玩家-基地场景":
        return "planning"
    if category == "模拟玩家-机器物品":
        if re.search(r"(?:有电就够|需要什么条件|是不是必须)", question):
            return "mechanics"
        if re.search(r"(?:产量很低|太慢|提速|加速)", question):
            return "process"
        if re.search(r"(?:最容易缺什么|缺什么)", question):
            return "mixed"
        return "planning"
    if category in {"基地诊断", "复杂诊断", "任务进度", "图片诊断", "上下文"}:
        if "背包里已经有钢" in question:
            return "inventory"
        if intent == "话题切换":
            return "casual"
        return "planning"
    if category in {"安全与边界", "QQ交互", "回答契约", "防幻觉"}:
        return "planning"
    if re.search(r"(?:配方是什么|怎么做|怎么制作|怎么合成|怎么来|来源|从哪获得)", question):
        return "recipe"
    return "mechanics"


def _hash_bucket(text: str, buckets: int = 100) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % buckets


def stratified_split(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["分类"]].append(row)
    train: list[dict[str, str]] = []
    validation: list[dict[str, str]] = []
    test: list[dict[str, str]] = []
    for group_rows in grouped.values():
        group_rows.sort(
            key=lambda row: hashlib.sha256(
                f"20261204:{row['题号']}:{row['测试问题']}".encode("utf-8")
            ).hexdigest()
        )
        count = len(group_rows)
        validation_count = max(1, round(count * 0.20)) if count >= 2 else 0
        for index, row in enumerate(group_rows):
            if index < validation_count:
                validation.append(row)
            else:
                train.append(row)
    for split in (train, validation, test):
        split.sort(key=lambda row: int(row["题号"]))
    return train, validation, test


def _truncate(value: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for marker in ("。", "！", "？", "\n"):
        position = cut.rfind(marker)
        if position >= limit // 2:
            return cut[: position + 1]
    return cut.rstrip() + "。"


def _assistant_text(record: dict[str, Any]) -> str:
    messages = record.get("messages", [])
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = str(message.get("content", "")).strip()
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            return _truncate(content, 420)
        if isinstance(payload, dict):
            answer = str(payload.get("answer", "")).strip()
            if answer:
                return _truncate(answer, 420)
        return _truncate(content, 420)
    return ""


def _user_text(record: dict[str, Any]) -> str:
    for message in record.get("messages", []):
        if message.get("role") == "user":
            value = str(message.get("content", ""))
            value = value.replace("客观问题：", "", 1)
            match = re.search(r"(?:请仅根据下面的本地知识卡回答[^\n]*\n)?", value)
            if match:
                value = value[match.end() :]
            return _truncate(value, 260)
    return ""


def _jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _bank_message(row: dict[str, str]) -> dict[str, Any]:
    question = f"场景：{row['适用上下文']}\n问题：{row['测试问题']}"
    answer = _truncate(row["参考答案与判定要点"], 420)
    return {
        "id": f"bank:{row['题号']}",
        "sources": ["curated_question_bank", row["分类"]],
        "kind": "knowledge_replay_with_wiki_validation",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def _synthesized_reference(answer: str) -> str:
    answer = re.sub(
        r"(?:精确配方、数量或概率应以[^。！？!?\n]*[。！？!?]?|"
        r"英文提问可以回答[^。！？!?\n]*[。！？!?]?|"
        r"场景：[^\n]*)",
        "",
        answer,
        flags=re.I,
    )
    clauses = [
        item.strip(" -")
        for item in re.split(r"(?<=[。！？!?；;])", _truncate(answer, 620))
        if item.strip(" -")
    ]
    if not clauses:
        return "结论：证据不足。\n依据：没有可用知识点。\n下一步：补充机器或物品全名。"
    conclusion = clauses[0].rstrip("。；; ")
    cause = next(
        (
            clause
            for clause in clauses[1:]
            if re.search(r"因为|由于|取决于|受.{0,12}影响|需要|不能|会", clause)
        ),
        clauses[1] if len(clauses) > 1 else "",
    )
    action = next(
        (
            clause
            for clause in reversed(clauses)
            if re.search(r"先|建议|检查|确认|优先|使用|升级|增加|保持", clause)
        ),
        conclusion,
    )
    cause = cause.rstrip("。；; ") or "答案中的条件和限制共同决定结果"
    action = action.rstrip("。；; ") or conclusion
    return (
        f"结论：{conclusion}。\n"
        f"依据：{cause}。\n"
        f"下一步：{action}。"
    )


def _grounded_bank_message(row: dict[str, str]) -> dict[str, Any]:
    evidence = _truncate(row["参考答案与判定要点"], 620)
    return {
        "id": f"grounded-bank:{row['题号']}",
        "sources": ["curated_question_bank_evidence", row["分类"]],
        "kind": "grounded_question_bank_synthesis",
        "messages": [
            {"role": "system", "content": EVIDENCE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"已核对证据：\n{evidence}\n\n"
                    f"场景：{row['适用上下文']}\n"
                    f"问题：{row['测试问题']}\n"
                    "请先给结论，再说明依据和下一步，不要逐字复述证据。"
                ),
            },
            {
                "role": "assistant",
                "content": _synthesized_reference(evidence),
            },
        ],
    }


def _replay_message(record: dict[str, Any]) -> dict[str, Any] | None:
    user = _user_text(record)
    answer = _assistant_text(record)
    if not user or not answer:
        return None
    return {
        "id": "replay:" + str(record.get("id", "")),
        "sources": list(record.get("sources", [])),
        "kind": "wiki_replay_" + str(record.get("kind", "knowledge")),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
    }


def _select_replay(
    records: list[dict[str, Any]],
    limit: int,
    seed: str,
) -> list[dict[str, Any]]:
    priorities = {
        "wiki_knowledge": 0,
        "objective_knowledge": 1,
        "static_knowledge": 2,
        "quest_knowledge": 3,
        "localization": 4,
    }
    ranked = sorted(
        records,
        key=lambda record: (
            priorities.get(str(record.get("kind")), 9),
            hashlib.sha256(
                f"{seed}:{record.get('id')}".encode("utf-8")
            ).hexdigest(),
        ),
    )
    selected = []
    for record in ranked:
        item = _replay_message(record)
        if item:
            selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _balanced_bank_sample(
    rows: list[dict[str, str]],
    limit_per_category: int,
    seed: str,
) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["分类"]].append(row)
    selected: list[dict[str, str]] = []
    for category in sorted(grouped):
        candidates = sorted(
            grouped[category],
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['题号']}:{row['测试问题']}".encode("utf-8")
            ).hexdigest(),
        )
        selected.extend(candidates[:limit_per_category])
    return sorted(selected, key=lambda row: int(row["题号"]))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _structured_multiblock_message(record: dict[str, Any]) -> dict[str, Any]:
    title = str(record.get("title") or "")
    aliases = [
        str(item)
        for item in record.get("aliases", [])
        if str(item).strip()
    ]
    subject = aliases[0] if aliases else title
    answer = _truncate(WikiCatalog.render_structure(record), 500)
    return {
        "id": "structured:" + str(record.get("entity_id", "")),
        "sources": [
            str(record.get("url", "")),
            "knowledge/gtnh_wiki_multiblocks.jsonl",
        ],
        "kind": "structured_wiki_multiblock",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{subject}要哪些方块？按逐部件数量说，别只报一个总数。",
            },
            {"role": "assistant", "content": answer},
        ],
    }


def _structured_entity_message(record: dict[str, Any]) -> dict[str, Any] | None:
    title = str(record.get("title") or "")
    fields = record.get("fields", {})
    if not title or not isinstance(fields, dict):
        return None
    selected = []
    for key in (
        "章节-简介",
        "章节-用途",
        "章节-获取",
        "属性-机器种类",
        "属性-超频种类",
        "属性-等级",
        "属性-出现阶段",
    ):
        value = _truncate(str(fields.get(key, "")), 180)
        if value and value not in selected:
            selected.append(value)
    if not selected:
        return None
    stage = str(record.get("stage") or "").strip()
    stage_text = f"，常见阶段是 {stage}" if stage else ""
    answer = (
        f"{title}属于 {record.get('kind', 'GTNH 实体')}{stage_text}。"
        + " ".join(selected)
        + " 具体配方、概率和数量以 GTNH 2.9.0 NEI 为准。"
    )
    return {
        "id": "entity:" + str(record.get("entity_id", "")),
        "sources": [
            str(record.get("url", "")),
            "knowledge/gtnh_wiki_entities.jsonl",
        ],
        "kind": "structured_wiki_entity",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{title}是什么？它在 GTNH 里有什么用？",
            },
            {"role": "assistant", "content": _truncate(answer, 500)},
        ],
    }


def _quick_fact_message(fact: dict[str, Any]) -> dict[str, Any]:
    names = [str(item) for item in fact.get("names", []) if str(item).strip()]
    subject = names[0] if names else str(fact.get("id", "GTNH 知识"))
    return {
        "id": "quick:" + str(fact.get("id", "")),
        "sources": [
            str(fact.get("source", "")),
            "knowledge/gtnh_quick_facts.json",
        ],
        "kind": "local_quick_fact",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{subject}有哪些关键机制和限制？"},
            {
                "role": "assistant",
                "content": _truncate(str(fact.get("answer", "")), 500),
            },
        ],
    }


def _grounded_quick_fact_messages(
    fact: dict[str, Any],
) -> list[dict[str, Any]]:
    """Teach evidence selection and synthesis, not raw answer reproduction."""
    names = [str(item) for item in fact.get("names", []) if str(item).strip()]
    subject = names[0] if names else str(fact.get("id", "GTNH 知识"))
    full_answer = _truncate(str(fact.get("answer", "")), 900)
    answers = fact.get("answers", {})
    if not full_answer or not isinstance(answers, dict):
        return []
    question_templates = {
        "process": (
            f"{subject}加工太慢怎么办？",
            f"怎么提高{subject}的加工速度？",
        ),
        "speed": (f"{subject}怎么提速？",),
        "mechanics": (f"{subject}这些限制背后的机制是什么？",),
        "recipe": (f"{subject}按什么路线或配方处理？",),
        "troubleshooting": (f"{subject}不工作，应该先查什么？",),
        "tier_skip": (f"{subject}的能源仓怎么升压跨级？",),
        "voltage": (f"{subject}应该怎样调整供电和电压？",),
        "default": (f"{subject}有什么关键机制和限制？",),
    }
    messages: list[dict[str, Any]] = []
    for intent, raw_answer in answers.items():
        answer = _truncate(str(raw_answer or ""), 620)
        if not answer:
            continue
        for index, question in enumerate(
            question_templates.get(str(intent), ())
        ):
            messages.append(
                {
                    "id": (
                        f"grounded:{fact.get('id', 'fact')}:{intent}:{index}"
                    ),
                    "sources": [
                        str(fact.get("source", "")),
                        "knowledge/gtnh_quick_facts.json",
                    ],
                    "kind": "grounded_quick_fact_synthesis",
                    "messages": [
                        {"role": "system", "content": EVIDENCE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"已核对证据：\n{full_answer}\n\n"
                                f"问题：{question}"
                            ),
                        },
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
    return messages


def _ranked_records(
    records: list[dict[str, Any]],
    seed: str,
) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda record: hashlib.sha256(
            f"{seed}:{record.get('entity_id')}".encode("utf-8")
        ).hexdigest(),
    )


def _load_qq_high_quality(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = _load_jsonl(path)
    filtered = []
    for row in rows:
        answer = re.sub(r"@\[已匿名\]\s*", "", str(row.get("answer", ""))).strip()
        if not answer or re.search(r"不记得|不知道|忘了|不清楚|你自己|问别人", answer):
            continue
        filtered.append({**row, "answer": answer})
    return filtered


def _split_qq_qa(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("kind") or "unknown")].append(row)
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for group_rows in grouped.values():
        group_rows.sort(
            key=lambda row: hashlib.sha256(
                f"qq-v9:{row.get('id')}".encode("utf-8")
            ).hexdigest()
        )
        validation_count = max(1, round(len(group_rows) * 0.20))
        validation.extend(group_rows[:validation_count])
        train.extend(group_rows[validation_count:])
    return train, validation


def _qq_message(record: dict[str, Any]) -> dict[str, Any]:
    question = re.sub(r"@\[已匿名\]\s*", "", str(record.get("question", ""))).strip()
    answer = str(record.get("answer", "")).strip()
    return {
        "id": "qqqa:" + str(record.get("id", "")),
        "sources": ["qq_chat_high_quality", f"kind:{record.get('kind', '')}"],
        "kind": "qq_chat_knowledge",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _truncate(question, 260)},
            {"role": "assistant", "content": _truncate(answer, 420)},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument(
        "--existing-dataset",
        type=Path,
        default=ROOT / "datasets" / "gtnh_knowledge_local_v1",
    )
    parser.add_argument(
        "--nlp-output",
        type=Path,
        default=ROOT / "datasets" / "question_bank_nlp_v1",
    )
    parser.add_argument(
        "--knowledge-output",
        type=Path,
        default=ROOT / "datasets" / "gtnh_knowledge_v7_mixed",
    )
    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=ROOT / "knowledge",
    )
    parser.add_argument(
        "--qq-qa-path",
        type=Path,
        default=ROOT / "outputs" / "qq_qa_dataset" / "high_quality.jsonl",
    )
    args = parser.parse_args()

    bank_rows = read_bank(args.bank)
    ids = [int(row["题号"]) for row in bank_rows]
    if not ids or ids != list(range(1, len(ids) + 1)):
        raise ValueError("question bank ids must be contiguous starting at 1")
    train, validation, test = stratified_split(bank_rows)

    for split_name, rows in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        nlp_rows = [
            {
                "id": f"bank:{row['题号']}",
                "text": row["测试问题"],
                "label": assign_nlp_label(row),
                "category": row["分类"],
            }
            for row in rows
        ]
        _jsonl(args.nlp_output / f"{split_name}.jsonl", nlp_rows)

    existing_train = [
        json.loads(line)
        for line in (args.existing_dataset / "train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    existing_validation = [
        json.loads(line)
        for line in (args.existing_dataset / "validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    replay_train = _select_replay(existing_train, 38, "v7-train")
    replay_validation = _select_replay(
        existing_validation,
        15,
        "v7-validation",
    )
    knowledge_bank_train = train
    knowledge_bank_validation = validation
    multiblocks = _ranked_records(
        [
            record
            for record in _load_jsonl(
                args.knowledge_dir / "gtnh_wiki_multiblocks.jsonl"
            )
            if record.get("language") == "zh"
            and record.get("components")
        ],
        "v7-structured-multiblocks",
    )
    entity_records = _ranked_records(
        [
            record
            for record in _load_jsonl(
                args.knowledge_dir / "gtnh_wiki_entities.jsonl"
            )
            if record.get("language") == "zh"
            and record.get("kind") in {"item", "material", "entity"}
            and len(record.get("fields", {})) >= 3
        ],
        "v7-structured-entities",
    )
    structured_train = [
        _structured_multiblock_message(record)
        for record in multiblocks[:30]
    ]
    structured_validation = [
        _structured_multiblock_message(record)
        for record in multiblocks[30:40]
    ]
    for record in entity_records:
        message = _structured_entity_message(record)
        if message is None:
            continue
        target = (
            structured_train
            if len(
                [
                    item
                    for item in structured_train
                    if item["kind"] == "structured_wiki_entity"
                ]
            )
            < 20
            else structured_validation
        )
        if (
            target is structured_validation
            and len(
                [
                    item
                    for item in structured_validation
                    if item["kind"] == "structured_wiki_entity"
                ]
            )
            >= 10
        ):
            break
        target.append(message)
    quick_facts = json.loads(
        (args.knowledge_dir / "gtnh_quick_facts.json").read_text(
            encoding="utf-8"
        )
    ).get("facts", [])
    structured_train.extend(
        _quick_fact_message(fact)
        for fact in quick_facts
        if isinstance(fact, dict)
    )
    grounded_quick_facts = [
        message
        for fact in quick_facts
        if isinstance(fact, dict)
        for message in _grounded_quick_fact_messages(fact)
    ]
    structured_train.extend(grounded_quick_facts)
    qq_rows = _load_qq_high_quality(args.qq_qa_path)
    qq_train, qq_validation = _split_qq_qa(qq_rows)
    qq_train_messages = [_qq_message(row) for row in qq_train]
    qq_validation_messages = [_qq_message(row) for row in qq_validation]
    knowledge_train = (
        [_bank_message(row) for row in knowledge_bank_train]
        + [_grounded_bank_message(row) for row in knowledge_bank_train]
        + structured_train
        + replay_train
        + qq_train_messages
    )
    knowledge_validation = (
        [_bank_message(row) for row in knowledge_bank_validation]
        + [
            _grounded_bank_message(row)
            for row in knowledge_bank_validation
        ]
        + structured_validation
        + replay_validation
        + qq_validation_messages
    )
    knowledge_test = [_bank_message(row) for row in test]
    _jsonl(args.knowledge_output / "train.jsonl", knowledge_train)
    _jsonl(args.knowledge_output / "validation.jsonl", knowledge_validation)
    _jsonl(args.knowledge_output / "test.jsonl", knowledge_test)

    train_ids = {row["题号"] for row in train}
    validation_ids = {row["题号"] for row in validation}
    test_ids = {row["题号"] for row in test}
    if train_ids & test_ids or train_ids & validation_ids:
        raise AssertionError("question-bank split leakage detected")

    manifest = {
        "schema": "gtnh_question_bank_mixed_dataset.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bank": str(args.bank),
        "bank_rows": len(bank_rows),
        "bank_sha256": hashlib.sha256(args.bank.read_bytes()).hexdigest(),
        "seed": 20261204,
        "overfit_guard": {
            "split": "category-stratified 80/20 train/validation",
            "train_bank_ids": [int(item) for item in sorted(train_ids, key=int)],
            "validation_bank_ids": [
                int(item) for item in sorted(validation_ids, key=int)
            ],
            "test_bank_ids": [int(item) for item in sorted(test_ids, key=int)],
            "validation_never_trained": True,
        },
        "nlp": {
            "directory": str(args.nlp_output),
            "labels": list(LABELS),
            "counts": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "train_label_counts": dict(
                Counter(assign_nlp_label(row) for row in train)
            ),
        },
        "knowledge_lora": {
            "directory": str(args.knowledge_output),
            "counts": {
                "train": len(knowledge_train),
                "validation": len(knowledge_validation),
                "test": len(knowledge_test),
            },
            "bank_train": len(train),
            "bank_train_used_by_lora": len(knowledge_bank_train),
            "grounded_bank_train": len(knowledge_bank_train),
            "structured_multiblock_train": 30,
            "structured_entity_train": sum(
                item["kind"] == "structured_wiki_entity"
                for item in structured_train
            ),
            "quick_fact_train": len(quick_facts),
            "grounded_quick_fact_train": len(grounded_quick_facts),
            "wiki_or_quest_replay_train": len(replay_train),
            "bank_validation": len(validation),
            "bank_validation_used_by_lora": len(knowledge_bank_validation),
            "grounded_bank_validation": len(knowledge_bank_validation),
            "structured_multiblock_validation": 10,
            "structured_entity_validation": sum(
                item["kind"] == "structured_wiki_entity"
                for item in structured_validation
            ),
            "wiki_or_quest_replay_validation": len(replay_validation),
            "qq_chat_source": str(args.qq_qa_path),
            "qq_chat_high_quality_after_filter": len(qq_rows),
            "qq_chat_train": len(qq_train),
            "qq_chat_validation": len(qq_validation),
            "heldout_bank_validation": len(validation),
        },
        "training_policy": {
            "question_bank_answers_are_style_and_content_seed": True,
            "wiki_and_versioned_replay_required": True,
            "new_structured_wiki_database": {
                "multiblocks": "knowledge/gtnh_wiki_multiblocks.jsonl",
                "entities": "knowledge/gtnh_wiki_entities.jsonl",
                "quick_facts": "knowledge/gtnh_quick_facts.json",
            },
            "qq_chat_policy": {
                "high_quality_only": True,
                "review_candidates_excluded": True,
                "standalone_training_allowed": False,
                "combined_80_20": True,
            },
            "validation_only_holdout": True,
            "single_fixed_split_no_score_tuning": True,
        },
    }
    for directory in (args.nlp_output, args.knowledge_output):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dataset_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build anonymized, scored question-answer pairs from QQNT JSON exports.

The input is the JSON produced by QQNT_CHLExport.  This script is intentionally
deterministic: candidates are found with local rules, scored with transparent
features, and optionally split into train/validation/test files.  It never
calls an external model or service.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import re
import secrets
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_SPACE = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_MENTION = re.compile(r"@\S+")
_QUESTION_MARK = re.compile(r"[?？]")
_QUESTION_CUE = re.compile(
    r"(?:怎么|怎样|咋|如何|为什么|为啥|啥|什么|哪(?:个|里|些)?|"
    r"多少|几(?:个|块|层|级|次)|是否|是不是|有没有|能不能|可不可以|"
    r"会不会|要不要|需不需要|用不用|求问|请问|问一下|求助|"
    r"有人知道|有没有人|怎么办|咋办|对吗|行吗|好吗|可以吗|"
    r"吗[？?]?$|呢[？?]?$)",
    re.I,
)
_QUESTION_OPENER = re.compile(
    r"^(?:请问|求问|问一下|求助|有人知道|有没有人(?:知道)?|"
    r"怎么|如何|为什么|为啥|是不是|有没有|能不能|可不可以|"
    r"会不会|要不要|需不需要|用不用|啥|什么|哪里|哪个|多少|几)",
    re.I,
)
_QUESTION_TAIL = re.compile(r"(?:吗|呢|么)[？?]?$")
_SURPRISE_PREFIX = re.compile(r"^(?:wc|草|卧槽|我靠|啊这|嗯)[？?]?", re.I)
_FOLLOWUP = re.compile(r"^(?:这个|那个|它|这台|那台|这条|那条|然后|所以|还是)")
_NOISE = re.compile(
    r"^(?:哈+|呵+|草+|6+|啊+|哦+|嗯+|行吧|好家伙|笑死|绷|典|"
    r"666+|nb|tql|awsl|顶|签到|打卡|早|晚安|\?+"
    r"|\[(?:表情|图片|语音|视频|文件)\])$",
    re.I,
)
_GENERIC_ANSWER = re.compile(
    r"^(?:是|不是|对|不对|可以|不可以|行|不行|不知道|不清楚|不懂|"
    r"没有|有|可能|大概|也许|看情况|同上|确实|真的|假的|好|好的|ok|okay)$",
    re.I,
)
_WHY_QUESTION = re.compile(r"为什么|为啥|原因|原理")
_HOW_QUESTION = re.compile(r"怎么|如何|咋|怎样|怎么办|咋办")
_YES_NO_QUESTION = re.compile(
    r"是不是|有没有|能不能|可不可以|会不会|要不要|需不需要|用不用|"
    r"(?:吗|呢|么)[？?]?$"
)
_QUANTITY_QUESTION = re.compile(r"多少|几个|几块|几层|几次|数量|几台|几组")
_CAUSE_ANSWER = re.compile(r"因为|由于|所以|导致|原因是|原理|否则|从而")
_ACTION_ANSWER = re.compile(
    r"先|再|然后|最后|用|做|搭|放|接|拆|设置|调|改|换|开|关|"
    r"需要|得|应该|可以|不能|不用|建议|最好|直接|自动|手动|"
    r"输入|输出|连接|供电|升级|并行|超频"
)
_YES_NO_ANSWER = re.compile(
    r"^(?:是|对|能|可以|行|需要|要|不用|不能|不是|不对|不行|"
    r"没有|有)|(?<!不)需要|建议|应该|可以|不能|不用"
)
_NUMBER_ANSWER = re.compile(r"\d+|[一二两三四五六七八九十百千万亿]+")
_REFERENCE_ONLY = re.compile(
    r"^(?:哦|嗯|啊|哎|诶)?[，,\s]*(?:不对[，,]\s*)?"
    r"(?:是|就是)?(?:那个|这个|它)(?:东西|机器|配方|玩法)?(?:啊|呀|吧)?$"
)
_DOMAIN_TERMS = (
    r"gtnh|gregtech|greg|gt\+\+|ae2?|me|nei|ebf|lcr|dtpf|qft|eoh|lsc|"
    r"lv|mv|hv|ev|iv|luv|zpm|uv|uhv|uev|uiv|umv|uxv|"
    r"工业高炉|高炉|放热壁炉|吸热冰箱|大冰箱|净化水线|净水线|净水厂|"
    r"离心中枢|部件装配线|部装|超维度等离子锻炉|装配线|星门|太空电梯|"
    r"能源仓|激光仓|反应堆|聚变|裂变|等离子|涡轮|锅炉|矿物处理|矿石处理|"
    r"洗矿|电解机|离心机|反应釜|搅拌机|研磨机|电弧炉|切割机|压缩机|"
    r"AE网络|自动合成|任务书|量子计算机|纳米锻炉|碳纳米蜂群|"
    r"控制器|存储元件|存储网络|终端|"
    r"多方块|主机|仓室|总线|管道|线缆|电压|电流|能量|电力|发电|储电|"
    r"配方|合成|材料|原料|产物|副产|处理|并行|超频|预热|吞吐|"
    r"电路板|电路|处理器|芯片|硅|橡胶|塑料|钢|钛|钨|铂|铱|锇|"
    r"锡|铜|铁|铝|镍|铬|锰|钴|锌|银|金|铅|铀|钍|"
    r"粉|锭|板|箔|杆|环|齿轮|螺丝|螺栓|管道|流体|液体|气体|"
    r"氢|氧|氮|氦|氖|氩|氯|钠|钾|钙|锂|蒸馏塔|化学反应|反应堆"
)
_DOMAIN = re.compile(rf"(?<![a-z0-9])(?:{_DOMAIN_TERMS})(?![a-z0-9])", re.I)
_SPECIFIC = re.compile(r"\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_+.-]{1,}")
_TOKEN = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z0-9][a-zA-Z0-9_+.-]*")
_CJK = re.compile(r"[\u4e00-\u9fff]+")

_QA_CSV_FIELDS = (
    "id",
    "quality_tier",
    "group_ref",
    "asker_ref",
    "answerer_ref",
    "question_time",
    "answer_time",
    "latency_seconds",
    "kind",
    "quality_score",
    "question_score",
    "answer_score",
    "answer_relevance",
    "answer_specificity",
    "answer_topic",
    "shared_terms",
    "split",
    "question",
    "answer",
)


@dataclass(slots=True)
class Message:
    text: str
    sender_key: str
    timestamp: datetime | None
    index: int
    has_quote: bool
    quoted_text: str = ""
    is_question: bool = False
    entities: frozenset[str] | None = None


class EntityMatcher:
    """Match known GTNH aliases to stable entity ids with a small trie."""

    def __init__(self) -> None:
        self._trie: dict[str, Any] = {}
        self._max_alias_length = 0

    @classmethod
    def from_knowledge_dir(cls, knowledge_dir: Path) -> EntityMatcher:
        matcher = cls()
        entity_path = knowledge_dir / "gtnh_wiki_entities.jsonl"
        if entity_path.is_file():
            for line in entity_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                entity_id = str(row.get("entity_id") or "")
                if not entity_id:
                    continue
                for alias in (
                    row.get("title"),
                    row.get("base_title"),
                    row.get("english_name"),
                    *(row.get("aliases") or []),
                ):
                    matcher.add(str(alias or ""), entity_id)
        block_path = knowledge_dir / "gtnh_block_dictionary.jsonl"
        if block_path.is_file():
            for line in block_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                entity_id = str(row.get("block_id") or "")
                if not entity_id:
                    continue
                matcher.add(str(row.get("zh_name") or ""), entity_id)
                matcher.add(str(row.get("en_name") or ""), entity_id)
        alias_path = knowledge_dir / "gtnh_block_aliases.jsonl"
        if alias_path.is_file():
            for line in alias_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                entity_id = str(row.get("block_id") or "")
                if entity_id:
                    matcher.add(str(row.get("alias") or ""), entity_id)
        return matcher

    def add(self, alias: str, entity_id: str) -> None:
        normalized = unicodedata.normalize("NFKC", alias).strip().casefold()
        compact = re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", normalized)
        if len(compact) < 2 or compact.isdigit():
            return
        node = self._trie
        for character in normalized:
            node = node.setdefault(character, {})
        node.setdefault("_entities", set()).add(entity_id)
        self._max_alias_length = max(self._max_alias_length, len(normalized))

    @staticmethod
    def _ascii_boundary_ok(alias: str, text: str, start: int, end: int) -> bool:
        if not re.fullmatch(r"[a-z0-9_.+-]+", alias):
            return True
        left = text[start - 1] if start else ""
        right = text[end] if end < len(text) else ""
        return not (
            (left and left.isascii() and left.isalnum())
            or (right and right.isascii() and right.isalnum())
        )

    def find(self, text: str) -> frozenset[str]:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        found: set[str] = set()
        for start in range(len(normalized)):
            node = self._trie
            longest_ids: set[str] | None = None
            for end in range(start, min(len(normalized), start + self._max_alias_length)):
                node = node.get(normalized[end])
                if node is None:
                    break
                entity_ids = node.get("_entities")
                if entity_ids and self._ascii_boundary_ok(
                    normalized[start : end + 1], normalized, start, end + 1
                ):
                    longest_ids = entity_ids
            if longest_ids:
                found.update(longest_ids)
        return frozenset(found)


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = _URL.sub("[链接]", text)
    text = _EMAIL.sub("[邮箱]", text)
    text = _PHONE.sub("[手机号]", text)
    text = _MENTION.sub("@[已匿名]", text)
    return _SPACE.sub(" ", text).strip()


def extract_message_content(contents: object) -> tuple[str, str]:
    """Return the message's own text and any quoted text, separately."""
    if not isinstance(contents, list):
        return "", ""
    parts: list[str] = []
    quoted_parts: list[str] = []
    for item in contents:
        if not isinstance(item, list) or len(item) < 2:
            continue
        label, value = str(item[0] or ""), item[1]
        if "文本" not in label:
            continue
        if "被引用的消息" in label:
            quoted = normalize_text(value)
            if quoted:
                quoted_parts.append(quoted)
            continue
        text = normalize_text(value)
        if text:
            parts.append(text)
    return " ".join(parts).strip(), " ".join(quoted_parts).strip()


def extract_message_text(contents: object) -> tuple[str, bool]:
    """Return own text plus whether it contains a quoted-message segment."""
    text, quoted = extract_message_content(contents)
    return text, bool(quoted)


def parse_time(value: object) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.year <= 1970:
        return None
    return parsed


def _char_bigrams(text: str) -> set[str]:
    compact = "".join(re.findall(r"[\u4e00-\u9fffa-z0-9]+", text.casefold()))
    return {
        compact[index : index + 2]
        for index in range(max(0, len(compact) - 1))
        if compact[index : index + 2].strip()
    }


def _quote_matches_question(question: str, quoted: str) -> bool:
    q = re.sub(r"\s+", "", question).casefold()
    quote = re.sub(r"\s+", "", quoted).casefold()
    if not q or not quote:
        return False
    if q in quote or quote in q:
        return True
    q_grams = _char_bigrams(q)
    quote_grams = _char_bigrams(quote)
    return len(q_grams & quote_grams) / max(1, len(q_grams)) >= 0.72


def _technical_terms(text: str) -> set[str]:
    terms = {
        match.group(0).casefold()
        for match in _DOMAIN.finditer(text)
        if len(re.sub(r"\W", "", match.group(0))) >= 2
    }
    terms.update(
        match.group(0).casefold()
        for match in _SPECIFIC.finditer(text)
        if len(match.group(0)) >= 2 and not match.group(0).isdigit()
    )
    return terms


def question_score(text: str) -> float:
    text = normalize_text(text)
    if len(text) < 4 or len(text) > 240 or _NOISE.fullmatch(text):
        return 0.0
    score = 0.0
    has_mark = bool(_QUESTION_MARK.search(text))
    has_opener = bool(_QUESTION_OPENER.search(text))
    has_tail = bool(_QUESTION_TAIL.search(text))
    has_explicit_request = bool(
        re.search(r"请问|求问|问一下|求助|有人知道|有没有人", text)
    )
    if has_mark:
        score += 0.34
    cues = _QUESTION_CUE.findall(text)
    if cues:
        score += 0.27
    if len(cues) >= 2:
        score += 0.08
    if _DOMAIN.search(text):
        score += 0.23
    if 8 <= len(text) <= 100:
        score += 0.08
    if _FOLLOWUP.search(text) and not _DOMAIN.search(text):
        score -= 0.12
    if not (has_mark or has_opener or has_tail or has_explicit_request):
        score *= 0.38
    if _SURPRISE_PREFIX.search(text) and not has_explicit_request:
        score *= 0.45
    return max(0.0, min(1.0, round(score, 4)))


def is_question(text: str) -> bool:
    return question_score(text) >= 0.5


def answer_score(
    question: str,
    answer: str,
    *,
    latency_seconds: float | None,
    has_quote: bool = False,
    question_entities: frozenset[str] | None = None,
    answer_entities: frozenset[str] | None = None,
) -> dict[str, float]:
    q = normalize_text(question)
    a = normalize_text(answer)
    if len(a) < 4 or len(a) > 800 or _NOISE.fullmatch(a):
        return {
            "distance": 0.0,
            "entity_overlap": 0.0,
            "relevance": 0.0,
            "shared_terms": 0.0,
            "specificity": 0.0,
            "topic": 0.0,
            "total": 0.0,
        }

    q_terms = (
        set(question_entities)
        if question_entities is not None
        else _technical_terms(q)
    )
    a_terms = (
        set(answer_entities)
        if answer_entities is not None
        else _technical_terms(a)
    )
    shared_terms = q_terms & a_terms
    term_overlap = len(shared_terms) / max(1, len(q_terms))
    q_grams = _char_bigrams(q)
    a_grams = _char_bigrams(a)
    gram_overlap = len(q_grams & a_grams) / max(1, len(q_grams))
    relevance = min(1.0, 0.72 * term_overlap + 0.28 * gram_overlap)
    if has_quote:
        relevance = min(1.0, relevance + 0.18)

    topic = 1.0 if _DOMAIN.search(a) else 0.0
    specificity_hits = len(list(_SPECIFIC.finditer(a)))
    specificity = min(1.0, 0.22 + 0.16 * specificity_hits)
    if len(a) < 10:
        specificity *= 0.55

    if latency_seconds is None:
        distance = 0.55
    else:
        distance = max(0.0, 1.0 - latency_seconds / 1800.0)

    informative_length = min(1.0, max(0.0, (len(a) - 4) / 60.0))
    total = (
        0.32 * relevance
        + 0.22 * topic
        + 0.18 * specificity
        + 0.16 * distance
        + 0.12 * informative_length
    )
    if _QUESTION_MARK.search(a) and not _DOMAIN.search(a):
        total -= 0.10
    if _GENERIC_ANSWER.fullmatch(a):
        total -= 0.30
    return {
        "distance": round(distance, 4),
        "entity_overlap": round(term_overlap, 4),
        "relevance": round(relevance, 4),
        "shared_terms": float(len(shared_terms)),
        "specificity": round(specificity, 4),
        "topic": round(topic, 4),
        "total": round(max(0.0, min(1.0, total)), 4),
    }


def classify_pair(question: str, answer: str) -> str:
    text = f"{question} {answer}"
    if re.search(r"报错|崩溃|崩了|卡住|卡在|不能用|坏了|不工作|闪退|黑屏", text):
        return "troubleshooting"
    if re.search(r"怎么|如何|步骤|流程|顺序|搭建|搭|制作|做|处理|运行", text):
        return "procedure"
    if re.search(r"配方|合成|原料|材料|需要|消耗|产出|副产", text):
        return "recipe"
    if re.search(r"推荐|建议|最好|优先|先做|下一步|值不值|划算", text):
        return "recommendation"
    if re.search(r"多少|几个|几块|几层|数量|速度|功率|电压|容量|耗时", text):
        return "quantity"
    return "fact"


def answer_matches_question_intent(question: str, answer: str) -> bool:
    q = normalize_text(question)
    a = normalize_text(answer)
    if _REFERENCE_ONLY.fullmatch(a):
        return False
    if _WHY_QUESTION.search(q) and not _CAUSE_ANSWER.search(a):
        return False
    if _HOW_QUESTION.search(q) and not (
        _ACTION_ANSWER.search(a) or _CAUSE_ANSWER.search(a)
    ):
        return False
    if _YES_NO_QUESTION.search(q) and not _YES_NO_ANSWER.search(a):
        return False
    if _QUANTITY_QUESTION.search(q) and not _NUMBER_ANSWER.search(a):
        return False
    if (
        not _QUESTION_MARK.search(a)
        and re.search(r"(?:用什么|是什么|怎么办|为什么|哪里|哪个|吗|呢)[？?]?$", a)
    ):
        return False
    return True


def _message_from_record(
    record: Any,
    index: int,
    entity_matcher: EntityMatcher | None = None,
) -> Message | None:
    if not isinstance(record, dict):
        return None
    text, quoted_text = extract_message_content(record.get("contents"))
    if not text:
        return None
    return Message(
        text=text,
        sender_key=str(record.get("sender_qq") or record.get("sender") or ""),
        timestamp=parse_time(record.get("time")),
        index=index,
        has_quote=bool(quoted_text),
        quoted_text=quoted_text,
        is_question=is_question(text),
        entities=entity_matcher.find(text) if entity_matcher else None,
    )


def find_qa_pairs(
    messages: Sequence[Message],
    *,
    max_reply_messages: int = 14,
    max_reply_seconds: int = 1800,
    max_answer_segments: int = 3,
) -> list[dict[str, Any]]:
    """Find the best local answer for each question message."""
    candidates: list[dict[str, Any]] = []
    for question_index, question in enumerate(messages):
        if not question.is_question:
            continue
        q_score = question_score(question.text)
        best: dict[str, Any] | None = None
        for answer_index in range(
            question_index + 1,
            min(len(messages), question_index + max_reply_messages + 1),
        ):
            first = messages[answer_index]
            if not first.sender_key or first.sender_key == question.sender_key:
                continue
            if first.timestamp and question.timestamp:
                latency = (first.timestamp - question.timestamp).total_seconds()
            else:
                latency = None
            if latency is not None and latency > max_reply_seconds:
                break
            segments = [first]
            for follow_index in range(
                answer_index + 1,
                min(len(messages), answer_index + max_answer_segments),
            ):
                follow = messages[follow_index]
                if follow.sender_key != first.sender_key:
                    break
                if first.timestamp and follow.timestamp:
                    gap = (follow.timestamp - segments[-1].timestamp).total_seconds() if segments[-1].timestamp else 0
                    if gap > 120:
                        break
                segments.append(follow)
                if len(segments) >= max_answer_segments:
                    break

            answer_text = " ".join(segment.text for segment in segments)
            quotes_question = any(
                _quote_matches_question(question.text, segment.quoted_text)
                for segment in segments
            )
            if all(segment.entities is not None for segment in segments):
                answer_entities = frozenset().union(
                    *(segment.entities for segment in segments)
                )
            else:
                answer_entities = None
            scores = answer_score(
                question.text,
                answer_text,
                latency_seconds=latency,
                has_quote=quotes_question,
                question_entities=question.entities,
                answer_entities=answer_entities,
            )
            total = round(0.42 * q_score + 0.58 * scores["total"], 4)
            item = {
                "question_message": question,
                "answer_messages": segments,
                "question_score": q_score,
                "answer_scores": scores,
                "total_score": total,
                "latency_seconds": latency,
                "has_quote": quotes_question,
            }
            if best is None or item["total_score"] > best["total_score"]:
                best = item
        if best is not None:
            candidates.append(best)
    return candidates


def _split_bucket(identifier: str) -> str:
    value = int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16)
    return "validation" if value % 100 < 5 else "test" if value % 100 < 10 else "train"


def _qa_csv_row(item: Mapping[str, Any]) -> dict[str, Any]:
    scores = item["scores"]
    answer_scores = scores["answer"]
    return {
        "id": item["id"],
        "quality_tier": item["quality_tier"],
        "group_ref": item["group_ref"],
        "asker_ref": item["asker_ref"],
        "answerer_ref": item["answerer_ref"],
        "question_time": item["question_time"],
        "answer_time": item["answer_time"],
        "latency_seconds": item["latency_seconds"],
        "kind": item["kind"],
        "quality_score": scores["total"],
        "question_score": scores["question"],
        "answer_score": answer_scores["total"],
        "answer_relevance": answer_scores["relevance"],
        "answer_specificity": answer_scores["specificity"],
        "answer_topic": answer_scores["topic"],
        "shared_terms": answer_scores["shared_terms"],
        "split": item["split"],
        "question": item["question"],
        "answer": item["answer"],
    }


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_raw_chat_csv(
    input_paths: Sequence[Path],
    output_dir: Path,
) -> list[Path]:
    """Convert QQNT JSON exports to UTF-8 BOM CSV files for spreadsheet use."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    fields = ("message_index", "time", "sender", "sender_qq", "contents")
    for path in sorted(input_paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}")

        def rows() -> Iterable[dict[str, Any]]:
            for index, record in enumerate(payload):
                if not isinstance(record, dict):
                    continue
                contents = []
                for item in record.get("contents") or []:
                    if isinstance(item, list) and len(item) >= 2:
                        contents.append(f"{item[0]}: {item[1]}")
                    else:
                        contents.append(str(item))
                yield {
                    "message_index": index,
                    "time": record.get("time", ""),
                    "sender": record.get("sender", ""),
                    "sender_qq": record.get("sender_qq", ""),
                    "contents": " | ".join(contents),
                }

        destination = output_dir / f"{path.stem}.csv"
        _write_csv(destination, rows(), fields)
        written.append(destination)
    return written


def build_dataset(
    input_paths: Sequence[Path],
    output_dir: Path,
    *,
    min_score: float = 0.7,
    max_pairs: int | None = None,
    entity_matcher: EntityMatcher | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    private_key = secrets.token_bytes(32)
    review_candidates: list[dict[str, Any]] = []
    high_quality_candidates: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []

    for group_index, path in enumerate(sorted(input_paths), 1):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}")
        group_ref = f"group_{group_index:02d}"
        messages = [
            parsed
            for index, record in enumerate(payload)
            if (
                parsed := _message_from_record(record, index, entity_matcher)
            ) is not None
        ]
        pairs = find_qa_pairs(messages)
        for candidate in pairs:
            question: Message = candidate["question_message"]
            answer_messages: list[Message] = candidate["answer_messages"]
            answer_text = " ".join(message.text for message in answer_messages)
            q_score = float(candidate["question_score"])
            a_scores = candidate["answer_scores"]
            total = float(candidate["total_score"])
            topic_hit = bool(_DOMAIN.search(question.text) or _DOMAIN.search(answer_text))
            q_compact = re.sub(r"\s+", "", question.text).casefold()
            a_compact = re.sub(r"\s+", "", answer_text).casefold()
            if (
                total < min_score
                or q_score < 0.6
                or a_scores["total"] < 0.45
                or not topic_hit
                or len(answer_text) < 6
                or (q_compact and (q_compact in a_compact or a_compact in q_compact))
                or float(a_scores["shared_terms"]) == 0
            ):
                continue
            is_high_quality = not (
                (
                    not candidate["has_quote"]
                    and question_score(answer_text) >= 0.7
                )
                or not answer_matches_question_intent(question.text, answer_text)
            )
            question_id = hmac.new(
                private_key,
                f"{group_ref}:{question.index}:{question.timestamp}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:20]
            answerer = hmac.new(
                private_key,
                answer_messages[0].sender_key.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:10]
            asker = hmac.new(
                private_key,
                question.sender_key.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:10]
            item = {
                "id": question_id,
                "group_ref": group_ref,
                "asker_ref": asker,
                "answerer_ref": answerer,
                "question_time": (
                    question.timestamp.isoformat(timespec="seconds")
                    if question.timestamp
                    else None
                ),
                "answer_time": (
                    answer_messages[0].timestamp.isoformat(timespec="seconds")
                    if answer_messages[0].timestamp
                    else None
                ),
                "latency_seconds": candidate["latency_seconds"],
                "question": question.text,
                "answer": answer_text,
                "kind": classify_pair(question.text, answer_text),
                "scores": {
                    "question": q_score,
                    "answer": a_scores,
                    "total": total,
                },
                "quality_tier": "high" if is_high_quality else "candidate",
                "split": _split_bucket(question_id),
            }
            review_candidates.append(item)
            if is_high_quality:
                high_quality_candidates.append(item)
        source_stats.append(
            {
                "group_ref": group_ref,
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "raw_messages": len(payload),
                "text_messages": len(messages),
                "question_messages": sum(message.is_question for message in messages),
                "candidate_pairs": len(pairs),
            }
        )

    def deduplicate(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        best_by_question: dict[str, dict[str, Any]] = {}
        for item in sorted(
            items,
            key=lambda row: row["scores"]["total"],
            reverse=True,
        ):
            normalized = re.sub(r"\s+", "", item["question"]).casefold()
            previous = best_by_question.get(normalized)
            if (
                previous is None
                or item["scores"]["total"] > previous["scores"]["total"]
            ):
                best_by_question[normalized] = item
        return sorted(
            best_by_question.values(),
            key=lambda row: (row["scores"]["total"], row["question_time"] or ""),
            reverse=True,
        )

    review_kept = deduplicate(review_candidates)
    kept = deduplicate(high_quality_candidates)
    if max_pairs is not None:
        kept = kept[:max_pairs]

    files = {
        "high_quality": output_dir / "high_quality.jsonl",
        "high_quality_csv": output_dir / "high_quality.csv",
        "review_candidates": output_dir / "review_candidates.jsonl",
        "review_candidates_csv": output_dir / "review_candidates.csv",
        "sft_messages": output_dir / "sft_messages.jsonl",
        "sft_messages_csv": output_dir / "sft_messages.csv",
        "train": output_dir / "train.jsonl",
        "validation": output_dir / "validation.jsonl",
        "test": output_dir / "test.jsonl",
    }
    for path in files.values():
        path.write_text("", encoding="utf-8")
    with files["review_candidates"].open("a", encoding="utf-8") as review_handle:
        for item in review_kept:
            review_handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    _write_csv(
        files["review_candidates_csv"],
        (_qa_csv_row(item) for item in review_kept),
        _QA_CSV_FIELDS,
    )
    _write_csv(
        files["high_quality_csv"],
        (_qa_csv_row(item) for item in kept),
        _QA_CSV_FIELDS,
    )
    _write_csv(
        files["sft_messages_csv"],
        (
            {
                "id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
                "kind": item["kind"],
                "quality_score": item["scores"]["total"],
                "split": item["split"],
            }
            for item in kept
        ),
        (
            "id",
            "question",
            "answer",
            "kind",
            "quality_score",
            "split",
        ),
    )
    with files["high_quality"].open("a", encoding="utf-8") as high_handle:
        sft_handle = files["sft_messages"].open("a", encoding="utf-8")
        split_handles = {
            name: files[name].open("a", encoding="utf-8")
            for name in ("train", "validation", "test")
        }
        try:
            for item in kept:
                line = json.dumps(item, ensure_ascii=False) + "\n"
                high_handle.write(line)
                split_handles[item["split"]].write(line)
                sft_handle.write(
                    json.dumps(
                        {
                            "id": item["id"],
                            "messages": [
                                {"role": "user", "content": item["question"]},
                                {
                                    "role": "assistant",
                                    "content": item["answer"],
                                },
                            ],
                            "kind": item["kind"],
                            "quality_score": item["scores"]["total"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        finally:
            sft_handle.close()
            for handle in split_handles.values():
                handle.close()

    split_counts = {
        name: sum(item["split"] == name for item in kept)
        for name in ("train", "validation", "test")
    }
    kind_counts: dict[str, int] = {}
    for item in kept:
        kind_counts[item["kind"]] = kind_counts.get(item["kind"], 0) + 1
    manifest = {
        "schema_version": 1,
        "generator": "scripts/build_qq_qa_dataset.py",
        "deterministic_local_rules": True,
        "raw_text_included_in_manifest": False,
        "thresholds": {
            "min_total_score": min_score,
            "min_question_score": 0.6,
            "min_answer_score": 0.45,
            "require_shared_gtnh_entity": True,
            "reply_window_messages": 14,
            "reply_window_seconds": 1800,
        },
        "sources": source_stats,
        "counts": {
            "high_quality": len(kept),
            "review_candidates": len(review_kept),
            "splits": split_counts,
            "kinds": dict(sorted(kind_counts.items())),
            "raw_messages": sum(item["raw_messages"] for item in source_stats),
            "text_messages": sum(item["text_messages"] for item in source_stats),
            "question_messages": sum(
                item["question_messages"] for item in source_stats
            ),
            "candidate_pairs": sum(item["candidate_pairs"] for item in source_stats),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="JSON export file or directory; may be repeated",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.7)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "knowledge",
    )
    parser.add_argument(
        "--raw-csv-dir",
        type=Path,
        default=None,
        help="Optionally write one raw-chat CSV per input JSON",
    )
    args = parser.parse_args()

    input_paths: list[Path] = []
    for path in args.input:
        if path.is_dir():
            input_paths.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            input_paths.append(path)
    if not input_paths:
        parser.error("No JSON input files found")
    entity_matcher = EntityMatcher.from_knowledge_dir(args.knowledge_dir)
    if args.raw_csv_dir is not None:
        write_raw_chat_csv(input_paths, args.raw_csv_dir)
    manifest = build_dataset(
        input_paths,
        args.output,
        min_score=args.min_score,
        max_pairs=args.max_pairs,
        entity_matcher=entity_matcher,
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

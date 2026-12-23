"""Single-model GTNH runtime with local Wiki retrieval and no NLP routers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.base_advisor.reasoning_tool import QwenReasoningPlan, QwenReasoningTool
from src.base_advisor.response_format import append_data_sources
from src.base_advisor.wiki_snapshot import WikiSnapshotStore

ROOT = Path(__file__).resolve().parents[2]
SYSTEM_PROMPT = """你是专用的 GTNH 2.9 中文助手。
先完整理解所有句子、前提、限制和后续追问，再直接回答问题。
知识问题只依据模型训练知识、Wiki 训练数据和本轮检索证据。
正文只输出一段以“结论：”开头的最终结论，不写“依据”“下一步”“建议”或其他章节。
需要比较时在同一结论中覆盖双方和选择条件。
不要输出分类标签、隐藏思考过程或伪造的库存与机器状态。
不要逐字复制大段 Wiki；应提炼、比较和推导。数据来源由运行时追加。"""

_HISTORY_FOOTER = re.compile(
    r"\n\n(?:AI 提醒：|玩家反馈（1–5）：).*$",
    re.S,
)


class UnifiedGTNHAdvisor:
    """One quantized Qwen adapter handles knowledge and conversation."""

    def __init__(
        self,
        *,
        base_model_dir: str | Path,
        adapter_dir: str | Path,
        wiki_snapshot_path: str | Path | Sequence[str | Path],
        wiki_catalog_dir: str | Path | None = None,
        device: str = "cuda",
        load_in_4bit: bool = True,
        max_input_tokens: int = 6144,
    ) -> None:
        self.base_model_dir = Path(base_model_dir)
        self.adapter_dir = Path(adapter_dir)
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.max_input_tokens = max(768, int(max_input_tokens))
        snapshot_values = (
            (wiki_snapshot_path,)
            if isinstance(wiki_snapshot_path, (str, Path))
            else tuple(wiki_snapshot_path)
        )
        self.wiki_snapshot = WikiSnapshotStore(snapshot_values)
        self.wiki_catalog_dir = (
            Path(wiki_catalog_dir) if wiki_catalog_dir else ROOT / "knowledge"
        )
        self.common_aliases = self._load_common_aliases()
        self.quick_facts = self._load_quick_facts()
        self.reasoning_tool = QwenReasoningTool()
        self.model: Any = None
        self.tokenizer: Any = None

    def _load_common_aliases(self) -> tuple[tuple[str, str], ...]:
        path = self.wiki_catalog_dir / "gtnh_common_aliases.jsonl"
        if not path.is_file():
            return ()
        aliases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            alias = str(record.get("alias", "")).strip()
            title = str(
                record.get("target_title")
                or record.get("target_base_title")
                or ""
            ).strip()
            if alias and title:
                aliases.append((alias, title))
        return tuple(sorted(aliases, key=lambda item: len(item[0]), reverse=True))

    def _load_quick_facts(self) -> tuple[dict[str, Any], ...]:
        path = self.wiki_catalog_dir / "gtnh_quick_facts.json"
        if not path.is_file():
            return ()
        payload = json.loads(path.read_text(encoding="utf-8"))
        facts = payload.get("facts", []) if isinstance(payload, dict) else []
        return tuple(item for item in facts if isinstance(item, dict))

    def _quick_fact_evidence(self, text: str) -> tuple[str, str | None]:
        normalized = str(text or "").casefold()
        scored = []
        for fact in self.quick_facts:
            names = [
                str(item).casefold()
                for item in fact.get("names", [])
                if str(item).strip()
            ]
            topics = [
                str(item).casefold()
                for item in fact.get("topics", [])
                if str(item).strip()
            ]
            name_matches = [item for item in names if item in normalized]
            if not name_matches:
                continue
            topic_matches = [item for item in topics if item in normalized]
            if (
                not topic_matches
                and re.search(r"怎么获得|怎么获取|如何获得|哪里获得|来源", normalized)
            ):
                continue
            score = max(len(item) for item in name_matches) * 10 + len(
                topic_matches
            ) * 4
            scored.append((score, fact))
        if not scored:
            return "", None
        _, fact = max(scored, key=lambda item: item[0])
        answers = fact.get("answers", {})
        answer = ""
        if isinstance(answers, dict):
            if re.search(r"几个等级|多少等级|几级|等级共有|一共有几", normalized):
                answer = str(answers.get("levels") or "")
            if not answer and re.search(
                r"太慢|太久|耗时|提速|加速|缩短|速度",
                normalized,
            ):
                answer = str(
                    answers.get("process")
                    or answers.get("speed")
                    or ""
                )
            if not answer:
                answer = str(answers.get("mechanics") or "")
        answer = answer or str(fact.get("answer") or "")
        fact_id = str(fact.get("id") or "unknown")
        source = f"knowledge/gtnh_quick_facts.json#{fact_id}"
        return f"《快速事实：{fact_id}》\n{answer}", source

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_dir,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        quantization = None
        if self.load_in_4bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_dir,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=quantization,
        )
        self.model = PeftModel.from_pretrained(
            base,
            self.adapter_dir,
            is_trainable=False,
        )
        self.model.eval()

    @staticmethod
    def _clean_history_content(value: str, limit: int = 700) -> str:
        cleaned = _HISTORY_FOOTER.sub("", str(value or "")).strip()
        return cleaned[-limit:] if len(cleaned) > limit else cleaned

    @staticmethod
    def _contextual_text(
        text: str,
        context_before: Sequence[str],
        conversation_history: Sequence[Mapping[str, str]],
    ) -> str:
        values = [
            str(item.get("content", "")).strip()
            for item in conversation_history
            if item.get("role") == "user"
        ]
        values.extend(str(item).strip() for item in context_before)
        unique = [
            item
            for item in dict.fromkeys(values)
            if item and item != text
        ]
        return "\n".join(unique[-3:])

    def _retrieval_queries(self, text: str, context: str) -> list[str]:
        queries = [text]
        normalized = text.casefold()
        if "净化水" in text and re.search(
            r"几个等级|多少等级|几级|等级共有|一共有几",
            text,
        ):
            queries.append("净化水")
        compact = re.sub(r"\s+", "", normalized)
        for alias, title in self.common_aliases:
            compact_alias = re.sub(r"\s+", "", alias.casefold())
            if compact_alias and compact_alias in compact:
                queries.append(title)
        if re.search(r"(?:\bEBF\b|工业高炉)", text, re.I):
            queries.append("工业高炉")
        elif "高炉" in text:
            queries.extend(
                [
                    "工业高炉",
                    "Minecraft 原版高炉 燃料 烧炼速度",
                ]
            )
        if "冰箱" in text and not any(
            word in normalized
            for word in (
                "真空冷冻机",
                "大冰箱",
                "吸热冰箱",
                "endothermic fridge",
                "enf",
            )
        ):
            queries.extend(["真空冷冻机 vacuum freezer", "吸热冰箱 endothermic fridge"])
        if context and (
            not text.strip()
            or re.search(r"它|这个|那个|刚才|继续|然后|那怎么办", text)
        ):
            queries.append(context)
        return list(dict.fromkeys(item for item in queries if item.strip()))

    def _wiki_evidence(
        self,
        text: str,
        context: str = "",
        *,
        pin_exact: bool = True,
    ) -> tuple[str, list[str], list[dict[str, Any]]]:
        fact_evidence, fact_source = self._quick_fact_evidence(text)
        hits = []
        seen = set()
        pinned = []
        for query in self._retrieval_queries(text, context):
            query_hits = self.wiki_snapshot.search(query, limit=6)
            for query_index, hit in enumerate(query_hits):
                should_pin = query_index == 0 and query.startswith(
                    "Minecraft "
                ) or (
                    query_index == 0
                    and query.split(" ", 1)[0]
                    in {"工业高炉", "真空冷冻机", "吸热冰箱", "净化水"}
                )
                key = (hit.title.casefold(), hit.url)
                if pin_exact and should_pin and all(
                    (item.title.casefold(), item.url) != key
                    for item in pinned
                ):
                    pinned.append(hit)
                if key in seen:
                    continue
                seen.add(key)
                hits.append(hit)
        hits.sort(key=lambda item: item.score, reverse=True)
        hits = pinned if pinned else hits[:4]
        sections = [fact_evidence] if fact_evidence else []
        sources = [fact_source] if fact_source else []
        metadata = []
        section_index = len(sections)
        for hit in hits:
            section_index += 1
            sections.append(
                f"[{section_index}] 《{hit.title}》 {hit.url}\n{hit.text[:1800]}"
            )
            if hit.url not in sources:
                sources.append(hit.url)
            metadata.append(
                {
                    "title": hit.title,
                    "url": hit.url,
                    "score": hit.score,
                    "updated": hit.updated,
                }
            )
        if fact_evidence:
            metadata.append(
                {
                    "title": "快速事实",
                    "url": fact_source,
                    "score": 1000.0,
                    "updated": "",
                }
            )
        return "\n\n".join(sections), sources, metadata

    @staticmethod
    def _wiki_topics(metadata: Sequence[Mapping[str, Any]]) -> set[str]:
        return {
            str(item.get("title", "")).casefold()
            for item in metadata
            if item.get("title") and item.get("title") != "快速事实"
        }

    def _wiki_verification(
        self,
        text: str,
        candidate: str,
        context: str,
    ) -> tuple[str, list[str], list[dict[str, Any]]]:
        # First search the candidate alone to detect a confidently wrong
        # topic. If it is too sparse, add the original question for coverage.
        verification, sources, metadata = self._wiki_evidence(
            candidate[:1600],
            pin_exact=False,
        )
        if not metadata:
            verification, sources, metadata = self._wiki_evidence(
                text + "\n" + candidate[:1600],
                context,
                pin_exact=False,
            )
        return verification, sources, metadata

    @classmethod
    def _plan_task_type(cls, text: str) -> str:
        frame = QwenReasoningTool.read_question(text)
        aspects = set(frame.get("requested_aspects", []))
        for candidate in (
            "process",
            "inventory",
            "planning",
            "recipe",
            "comparison",
            "structure",
            "mechanics",
        ):
            if candidate in aspects:
                return "mechanics" if candidate in {
                    "comparison",
                    "structure",
                } else candidate
        return "unified"

    @staticmethod
    def _required_terms(text: str) -> tuple[str, ...]:
        if "净化水" not in text and "净水" not in text and "水线" not in text:
            return ()
        if re.search(r"几个等级|多少等级|几级|等级共有|一共有几", text):
            return (
                "8 个标准等级",
                "一级",
                "八级",
            )
        if "慢" in text:
            return (
                "120",
                "不能普通超频|无法超频|不能超频",
                "并行|吞吐|批量|产能",
                "数据棒|闪存",
                "输入",
                "输出",
            )
        if any(word in text for word in ("卡住", "不运行", "停机", "不动")):
            return (
                "总控",
                "数据棒|闪存",
                "覆盖板",
                "输入",
                "输出",
                "30 秒|30s",
            )
        return ("净水厂", "净化单元", "不能普通超频|无法超频|不能超频")

    @staticmethod
    def _compose_prompt(
        text: str,
        evidence: str,
        plan: QwenReasoningPlan,
        correction: str,
        context: str,
        verification_evidence: str = "",
    ) -> str:
        return (
            SYSTEM_PROMPT
            + "\n\n"
            + plan.prompt()
            + (
                "\n\n【上一轮内部核查失败原因】\n" + correction
                if correction
                else ""
            )
            + "\n\n【最近对话上下文】\n"
            + (context or "无")
            + "\n\n【Wiki 检索证据】\n"
            + (evidence or "本轮没有检索到相关 Wiki 页面。")
            + (
                "\n\n【候选答案二次核对证据】\n" + verification_evidence
                if verification_evidence
                else ""
            )
            + "\n\n【用户问题】\n"
            + text
        )

    @staticmethod
    def _conclusion_only(answer: str) -> str:
        value = str(answer or "").strip()
        match = re.search(
            r"结论\s*[:：]\s*(.+?)(?=\n\s*(?:依据|下一步|数据来源|"
            r"AI\s*提醒|参考资料|玩家反馈)\s*[:：]?|$)",
            value,
            re.S,
        )
        conclusion = match.group(1).strip() if match else value
        next_step = re.search(
            r"下一步\s*[:：]\s*(.+?)(?=\n\s*(?:数据来源|AI\s*提醒|"
            r"参考资料|玩家反馈)\s*[:：]?|$)",
            value,
            re.S,
        )
        if next_step:
            extra = next_step.group(1).strip().rstrip("。")
            if extra and extra not in conclusion:
                conclusion = conclusion.rstrip("。") + "；" + extra + "。"
        if not conclusion:
            return "结论：暂时没有足够可靠的数据。"
        if not re.match(r"^结论\s*[:：]", conclusion):
            conclusion = "结论：" + conclusion
        return conclusion

    def diagnose(
        self,
        *,
        text: str,
        context_before: Sequence[str] = (),
        image_path: str | Path | None = None,
        requirements: Sequence[Mapping[str, Any]] = (),
        max_new_tokens: int = 384,
        conversation_history: Sequence[Mapping[str, str]] = (),
        casual_use_style: bool = False,
        server_id: str = "local",
        group_id: str = "private",
        user_id: str = "local",
        base_id: str = "local:default",
    ) -> dict[str, Any]:
        self._load()
        import torch

        context = self._contextual_text(
            text,
            context_before,
            conversation_history,
        )
        evidence, sources, wiki_metadata = self._wiki_evidence(text, context)
        task_type = self._plan_task_type(
            "\n".join(item for item in (context, text) if item)
        )
        if not evidence:
            task_type = "casual"
        route = {
            "scan_ae": False,
            "question_type": "objective" if evidence else "casual",
            "route": "knowledge" if evidence else "casual_chat",
            "semantic_task": task_type,
            "task_type": task_type,
            "single_model": True,
            "nlp_used": False,
            "wiki_hits": wiki_metadata,
        }
        plan = self.reasoning_tool.prepare(
            text,
            task_type=task_type,
            route=route,
            live_data_available=False,
        )
        required_terms = self._required_terms(text)
        correction = ""
        attempts = []
        accepted = ""
        review: dict[str, Any] = {}
        latest_verification: dict[str, Any] = {}
        latest_sources = list(sources)
        for attempt in range(self.reasoning_tool.max_attempts):
            prompt = self._compose_prompt(
                text,
                evidence,
                plan,
                correction,
                context,
            )
            messages = [{"role": "system", "content": prompt}]
            for item in conversation_history[-8:]:
                role = str(item.get("role", ""))
                content = self._clean_history_content(
                    str(item.get("content", ""))
                )
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
            messages.append({"role": "user", "content": text})
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except (TypeError, ValueError):
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            encoded = self.tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            ids = encoded["input_ids"].to(self.device)
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.55,
                    top_p=0.90,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            candidate = self.tokenizer.decode(
                output[0, ids.shape[-1] :],
                skip_special_tokens=True,
            ).strip()
            (
                verification_evidence,
                verification_sources,
                verification_metadata,
            ) = self._wiki_verification(text, candidate, context)
            combined_evidence = "\n\n".join(
                item
                for item in (evidence, verification_evidence)
                if item
            )
            review = self.reasoning_tool.review(
                candidate,
                plan,
                evidence=combined_evidence or text,
                required_terms=required_terms,
            )
            initial_topics = self._wiki_topics(wiki_metadata)
            verification_topics = self._wiki_topics(verification_metadata)
            candidate_lower = candidate.casefold()
            positioned_topics = [
                (candidate_lower.find(topic), topic)
                for topic in verification_topics
                if candidate_lower.find(topic) >= 0
            ]
            candidate_primary_topic = (
                min(positioned_topics, key=lambda item: item[0])[1]
                if positioned_topics
                else ""
            )
            primary_topic_mismatch = bool(
                initial_topics
                and candidate_primary_topic
                and candidate_primary_topic not in initial_topics
            )
            topic_mismatch = bool(
                initial_topics
                and verification_topics
                and (
                    initial_topics.isdisjoint(verification_topics)
                    or primary_topic_mismatch
                )
            )
            if topic_mismatch:
                review["issues"].append("wiki_verification_topic_mismatch")
                review["confidence"] = round(
                    max(0.0, float(review["confidence"]) - 0.45),
                    3,
                )
                review["passed"] = False
                review["retry_instruction"] = (
                    "候选答案二次检索到了不同主题的 Wiki 页面。"
                    "保留原问题实体，重新核对候选答案是否答成了别的问题，"
                    "修正后只输出结论。"
                )
            latest_verification = {
                "topics": [
                    item.get("title")
                    for item in verification_metadata
                    if item.get("title") != "快速事实"
                ],
                "topic_mismatch": topic_mismatch,
                "candidate_primary_topic": candidate_primary_topic,
            }
            if not topic_mismatch:
                supported_urls = {
                    str(item.get("url", ""))
                    for item in verification_metadata
                    if str(item.get("title", "")).casefold() in initial_topics
                }
                for source in verification_sources:
                    if (
                        source in supported_urls
                        and source not in latest_sources
                    ):
                        latest_sources.append(source)
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "confidence": review["confidence"],
                    "passed": review["passed"],
                    "issues": review["issues"],
                    "wiki_verification_topics": latest_verification["topics"],
                    "wiki_verification_topic_mismatch": topic_mismatch,
                }
            )
            if review["passed"]:
                accepted = candidate
                break
            correction = (
                review.get("retry_instruction")
                or "二次核对未通过，重新检查问题实体和 Wiki 证据。"
            )
        answer = accepted or (
            self.reasoning_tool.compose_verified_fallback(
                text,
                evidence,
                plan,
            )
            if evidence
            else (
                "你好，我在。今天想聊 GTNH 进度、机器问题，"
                "还是随便聊聊都可以。"
                if task_type == "casual"
                else "我暂时没有找到可靠的 GTNH 资料。"
            )
        )
        if evidence:
            answer = self._conclusion_only(answer)
            answer = append_data_sources(answer, latest_sources)
        route["single_model_generation"] = {
            "attempts": attempts,
            "accepted": bool(accepted),
            "review": review,
        }
        route["wiki_verification"] = {
            key: value
            for key, value in latest_verification.items()
            if key != "evidence"
        }
        return {
            "mode": "knowledge" if evidence else "casual",
            "route": route,
            "observation": {
                "schema": "unified_observation.v1",
                "services": {
                    "ae_inventory": {
                        "called": False,
                        "reason": "single_model_knowledge_runtime",
                    }
                },
            },
            "raw": "",
            "parse_ok": True,
            "diagnosis": {
                "answer": answer,
                "sources": latest_sources,
                "single_model": True,
            },
        }

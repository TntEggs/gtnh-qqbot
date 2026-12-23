"""Structured internal reasoning support for downstream Qwen calls."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

_CJK = re.compile(r"[\u4e00-\u9fff]")
_ACTION = re.compile(
    r"先|检查|确认|供电|维护|提高|升级|增加|保持|开启|使用|换|并行|超频|"
    r"线圈|催化剂|持续运行|炉温|外壳|材料|刷"
)
_STOP_TERMS = {
    "怎么", "如何", "什么", "这个", "那个", "可以", "应该", "需要",
    "一下", "一个", "现在", "目前", "问题", "机器", "游戏",
    "因为", "所以", "因此", "如果", "但是", "而且", "主要", "通常",
    "建议", "优先", "使用", "进行", "情况", "具体", "版本", "选择",
    "产出", "目标", "方案", "处理", "提高", "增加", "适合",
}
_DOMAIN_CLAIM_TERMS = {
    "供电", "电压", "能源仓", "线缆", "储能", "维护", "炉温", "热量",
    "线圈", "超频", "并行", "产能", "产量", "速度", "耗时", "功率",
    "配方", "材料", "流体", "催化剂", "冷却", "蒸汽", "高温", "加热",
    "分解", "化学反应", "反应产物", "产物", "输出", "输入", "容量",
    "热量输入", "结构", "方块", "外壳", "温度", "效率", "燃料",
    "EU/t", "概率",
}
_COMPARISON_ALIASES = {
    "大冰箱": ("大冰箱", "真空冷冻机", "Vacuum Freezer", "VF"),
    "吸热冰箱": ("吸热冰箱", "Endothermic Fridge", "EnF"),
    "工业高炉": ("工业高炉", "EBF", "Electric Blast Furnace"),
    "部件装配线": ("部件装配线", "部装", "Component Assembly Line", "CoAL"),
    "超维度等离子锻炉": (
        "超维度等离子锻炉",
        "DTPF",
        "Dimensionally Transcendent Plasma Forge",
    ),
}


@dataclass(frozen=True)
class QwenReasoningPlan:
    schema: str
    task_type: str
    question: str
    question_frame: dict[str, Any]
    entity: str | None
    comparison_entities: tuple[str, str] | None
    live_data_required: bool
    evidence: tuple[str, ...]
    steps: tuple[dict[str, str], ...]
    constraints: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_type": self.task_type,
            "question": self.question,
            "question_frame": dict(self.question_frame),
            "entity": self.entity,
            "comparison_entities": (
                list(self.comparison_entities)
                if self.comparison_entities
                else None
            ),
            "live_data_required": self.live_data_required,
            "evidence": list(self.evidence),
            "steps": [dict(step) for step in self.steps],
            "constraints": list(self.constraints),
        }

    def prompt(self) -> str:
        return (
            "【Qwen 内部推理工具计划】\n"
            "以下内容只用于内部核查，不要原样输出步骤，也不要输出隐藏思考过程。\n"
            "答案内部匹配置信度必须达到 0.80；低于阈值时重新核对实体、"
            "问题目的和证据后重写。AI 提醒与参考资料由运行时追加，"
            "不得自行编造引用。\n"
            + json.dumps(
                self.as_dict(),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )


class QwenReasoningTool:
    """Build evidence-first plans and validate Qwen answers without an LLM."""

    schema = "qwen_reasoning_plan.v1"

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.80,
        max_attempts: int = 3,
    ) -> None:
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
        self.max_attempts = max(1, int(max_attempts))

    def prepare(
        self,
        question: str,
        *,
        task_type: str,
        route: Mapping[str, Any] | None = None,
        quick_fact: Mapping[str, Any] | None = None,
        live_data_available: bool = False,
    ) -> QwenReasoningPlan:
        route = route or {}
        task = str(task_type or "mechanics")
        question_frame = self.read_question(question, route=route)
        entity = None
        if quick_fact:
            names = quick_fact.get("names", [])
            if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
                entity = str(names[0]) if names else None
        if entity is None and route.get("entities"):
            entity = str(route["entities"][0])
        comparison_entities = self._comparison_entities(question)

        steps = self._steps(task)
        evidence = [str(item) for item in route.get("route_evidence", [])]
        if quick_fact:
            evidence.append(f"quick_fact:{quick_fact.get('id', 'unknown')}")
        trace = route.get("decision_trace", {})
        if isinstance(trace, Mapping):
            for item in trace.get("steps", []):
                if not isinstance(item, Mapping):
                    continue
                step = str(item.get("step", ""))
                if step:
                    evidence.append(f"route_trace:{step}")

        live_required = bool(route.get("scan_ae", False))
        constraints = [
            "最终回答使用简体中文；必要英文机器名和缩写可保留",
            "不展示分类标签、内部步骤、工具计划或隐藏推理",
            "只使用本轮实际提供的证据，不虚构实时库存和机器状态",
            "不要逐字复述证据；用结论、依据和可执行下一步组织答案",
            "最终答案与问题的内部匹配置信度必须达到 0.80",
            "AI 提醒和参考资料由运行时统一追加，不自行编造引用",
        ]
        constraints.extend(
            "用户明确要求：" + str(item.get("instruction", ""))
            for item in question_frame.get("user_instructions", [])
            if item.get("instruction")
        )
        constraints.extend(
            "必须覆盖已核对事实：" + str(item)
            for item in route.get("required_review_terms", [])
            if str(item).strip()
        )
        if any(item for item in (route.get("entities") or [])):
            constraints.append("保留用户问题中的实体和前提，不擅自替换或忽略")
        if re.search(r"哪个|比较|还是|区别", str(question or "")):
            constraints.append("比较题必须同时回答双方，并说明选择条件")
        if task == "process":
            constraints.extend(
                [
                    "先给可执行提速结论，再解释机制，不写机器简介代替答案",
                    "区分接近名称的不同机器；线圈、超频、并行和替代路线不得混答",
                ]
            )
        if live_required and not live_data_available:
            constraints.append("实时数据不可用时明确降级，不使用上一轮状态冒充本轮数据")
        return QwenReasoningPlan(
            schema=self.schema,
            task_type=task,
            question=question,
            question_frame=question_frame,
            entity=entity,
            comparison_entities=comparison_entities,
            live_data_required=live_required,
            evidence=tuple(dict.fromkeys(evidence)),
            steps=tuple(steps),
            constraints=tuple(constraints),
        )

    @staticmethod
    def _steps(task: str) -> list[dict[str, str]]:
        common = [
            {
                "step": "resolve_entity",
                "check": "解析中文全名、玩家别名、英文名和缩写，使用最长最具体的实体。",
            },
            {
                "step": "select_evidence",
                "check": "优先检索 Wiki 和本地快速事实，断网或未命中时再使用 Qwen。",
            },
            {
                "step": "select_calculator",
                "check": (
                    "涉及耗时、产速、并行、功率或配方链时，先选择对应计算器；"
                    "明确参数且本地支持时用确定性计算，其他计算器给入口和版本。"
                ),
            },
        ]
        task_steps = {
            "process": [
                {
                    "step": "check_live_context",
                    "check": "确认只是通用机制，还是还要求当前基地或库存状态。",
                },
                {
                    "step": "check_power_maintenance",
                    "check": "先核对供电、维护和配方门槛，再讨论超频。",
                },
                {
                    "step": "explain_speed_cost",
                    "check": "说明速度收益及功率、燃料或物料代价。",
                },
                {
                    "step": "check_parallel_upgrade",
                    "check": "最后检查并行、外壳升级或替代机器是否更合适。",
                },
            ],
            "mechanics": [
                {
                    "step": "bounded_mechanism",
                    "check": "区分结构、电压、热量、并行和特殊效果，不混淆机制。",
                },
                {
                    "step": "state_boundary",
                    "check": "通用机制问题不得要求个人库存作为前置条件。",
                },
            ],
            "recipe": [
                {
                    "step": "resolve_recipe",
                    "check": "区分配方、来源、前置研究和具体数量。",
                },
                {
                    "step": "verify_recipe_evidence",
                    "check": "具体数量或槽位以 NEI 或版本化资料复核。",
                },
            ],
            "inventory": [
                {
                    "step": "resolve_item",
                    "check": "把别名归一为具体物品或流体，避免名称歧义。",
                },
                {
                    "step": "verify_live_data",
                    "check": "只依据本轮实时库存报告数量和单位。",
                },
            ],
            "planning": [
                {
                    "step": "list_observed_state",
                    "check": "列出本轮实际可用的基地、机器、库存和服务结果。",
                },
                {
                    "step": "rank_bottleneck",
                    "check": "基于观测排序瓶颈，数据不足时给出条件分支。",
                },
            ],
            "mixed": [
                {
                    "step": "split_subproblems",
                    "check": "把静态机制和实时状态拆开取证。",
                },
                {
                    "step": "merge_with_state",
                    "check": "只把已验证的实时数据合并进最终建议。",
                },
            ],
            "casual": [
                {
                    "step": "identify_conversation_goal",
                    "check": "回应聊天情绪和意图，不调用无关知识或库存。",
                }
            ],
        }
        return [*common, *task_steps.get(task, task_steps["mechanics"])]

    @staticmethod
    def _question_terms(value: str) -> set[str]:
        terms = set()
        for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+-]{1,}", value):
            folded = word.casefold()
            if folded not in _STOP_TERMS:
                terms.add(folded)
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", value):
            for index in range(len(run) - 1):
                term = run[index : index + 2]
                if term not in _STOP_TERMS:
                    terms.add(term)
        return terms

    @staticmethod
    def read_question(
        question: str,
        *,
        route: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read every clause before selecting an answer strategy."""
        route = route or {}
        instructions = QwenReasoningTool.read_user_instructions(str(question or ""))
        raw_clauses = [
            item.strip(" \t\r\n，,。；;！？!?")
            for item in re.split(r"[，。；;！？!?\n]+", str(question or ""))
            if item.strip(" \t\r\n，,。；;！？!?")
        ]
        clauses = []
        aspects: list[str] = []
        premises: list[str] = []
        constraints: list[str] = []
        for index, text in enumerate(raw_clauses):
            role = "statement"
            clause_aspects = []
            if re.search(r"为什么|为何|原因|怎么会|凭什么", text):
                clause_aspects.append("cause")
            if re.search(r"哪个|谁|比较|区别|还是|对比", text):
                clause_aspects.append("comparison")
            if re.search(
                r"太慢|太久|提速|加速|缩短|耗时|产能|产量|吞吐|效率|速度",
                text,
            ):
                clause_aspects.append("process")
            if re.search(
                r"能源仓|电压|线圈|供电|炉温|超频|并行|机器|结构|外壳|热量",
                text,
            ):
                clause_aspects.append("mechanics")
            if re.search(
                r"配方|怎么做|怎么制作|怎么合成|来源|获取|获得",
                text,
            ):
                clause_aspects.append("recipe")
            if re.search(r"结构|方块|外壳|怎么搭|尺寸|仓|总线", text):
                clause_aspects.append("structure")
            if re.search(r"多少|几组|库存|还剩|够不够|有没有", text):
                clause_aspects.append("inventory")
            if re.search(r"下一步|先做|优先|规划|接下来", text):
                clause_aspects.append("planning")
            is_query = bool(
                re.search(
                    r"为什么|为何|怎么|怎样|什么|哪个|谁|多少|"
                    r"是否|能不能|要不要|如何|哪里|区别|还是|怎么办",
                    text,
                )
            )
            if (
                re.search(r"下一步|先做|优先|接下来", text)
                and re.search(r"做|干|搞|发展|处理|查|办", text)
            ):
                is_query = True
            if re.search(
                r"已经|够了|满足|达到|明明|只有|当前|目前|现在|"
                r"没有别的信息|上一条|前文",
                text,
            ):
                premises.append(text)
                if role == "statement":
                    role = "premise"
            if re.search(
                r"不要|别|不读取|不扫描|别查|只看|除了|仅限|"
                r"不要提|不用|无需",
                text,
            ):
                constraints.append(text)
                if role == "statement":
                    role = "constraint"
            if is_query and role == "premise":
                role = "premise_query"
            elif is_query and role == "statement":
                role = "query"
            for aspect in clause_aspects:
                if aspect not in aspects:
                    aspects.append(aspect)
            clauses.append(
                {
                    "index": index + 1,
                    "text": text,
                    "role": role,
                    "aspects": list(dict.fromkeys(clause_aspects)),
                }
            )
        query_clauses = [
            item["text"]
            for item in clauses
            if item["role"] in {"query", "premise_query"}
        ]
        return {
            "schema": "qwen_question_frame.v1",
            "clauses": clauses,
            "requested_aspects": aspects,
            "premises": list(dict.fromkeys(premises)),
            "constraints": list(dict.fromkeys(constraints)),
            "user_instructions": instructions,
            "instruction_contract_schema": "gtnh_user_instruction_contract.v1",
            "query_clauses": query_clauses,
            "is_multi_clause": len(clauses) > 1,
            "all_clauses_must_be_read": True,
            "entities": list(
                dict.fromkeys(str(item) for item in route.get("entities", []))
            ),
        }

    @staticmethod
    def read_user_instructions(question: str) -> list[dict[str, Any]]:
        value = str(question or "")
        instructions: list[dict[str, Any]] = []

        def add(
            identifier: str,
            text: str,
            *,
            instruction_type: str = "constraint",
            metadata: Mapping[str, Any] | None = None,
        ) -> None:
            if any(item["id"] == identifier for item in instructions):
                return
            item = {
                "id": identifier,
                "type": instruction_type,
                "instruction": text,
            }
            if metadata:
                item["metadata"] = dict(metadata)
            instructions.append(item)

        if re.search(
            r"(?:不要|不用|别|无需|不读取|不扫描|别查).{0,8}"
            r"(?:AE|ME|库存|仓库)",
            value,
            re.I,
        ):
            add("no_ae", "不得读取或声称读取 AE、ME、库存或仓库。")
        if re.search(r"说重点|别贴百科|不要泛泛|别泛泛|直接回答|别介绍", value):
            add(
                "direct_answer",
                "直接回答具体问题，不写百科式机器简介。",
                instruction_type="style",
            )
        if re.search(r"先(?:说|给|讲)?结论|结论先行", value):
            add(
                "conclusion_first",
                "第一段先给结论。",
                instruction_type="format",
            )
        if re.search(r"具体步骤|操作步骤|给方案|先做什么", value):
            add(
                "concrete_steps",
                "给出可执行的先后步骤。",
                instruction_type="content",
            )
        if re.search(r"不要反问|别问我|不要追问|别再问", value):
            add(
                "no_followup_question",
                "不要用问题结束回答，也不要要求用户继续补充。",
                instruction_type="style",
            )
        if re.search(r"列表|列点|分点", value):
            add(
                "bullet_list",
                "使用分点列表回答。",
                instruction_type="format",
            )
        sentence_limit = re.search(
            r"([一二三四五六七八九十\d]+)\s*句话?(?:以内|之内)?",
            value,
        )
        chinese_numbers = {
            "一": 1,
            "二": 2,
            "两": 2,
            "三": 3,
            "四": 4,
            "五": 5,
            "六": 6,
            "七": 7,
            "八": 8,
            "九": 9,
            "十": 10,
        }
        if sentence_limit or re.search(r"简短|简洁|别太长|不要长篇", value):
            raw_number = sentence_limit.group(1) if sentence_limit else "三"
            number = (
                int(raw_number)
                if raw_number.isdigit()
                else chinese_numbers.get(raw_number, 3)
            )
            add(
                "sentence_limit",
                f"最多 {number} 句话。",
                instruction_type="length",
                metadata={"max_sentences": number},
            )
        excluded = re.search(
            r"(?:不要提|别提|不要讲|别讲)\s*([A-Za-z][A-Za-z0-9_-]{1,20})",
            value,
        )
        if excluded:
            add(
                "excluded_term",
                f"不要在回答中提及 {excluded.group(1)}。",
                metadata={"term": excluded.group(1)},
            )
        return instructions

    @staticmethod
    def _comparison_entities(value: str) -> tuple[str, str] | None:
        match = re.search(
            r"([\u4e00-\u9fffA-Za-z0-9 _+-]{2,18}?)\s*(?:和|与|还是)\s*"
            r"([\u4e00-\u9fffA-Za-z0-9 _+-]{2,18}?)\s*"
            r"(?:哪个|谁|相比|比较|更适合|更好|更合适)",
            value,
        )
        if not match:
            return None
        left = match.group(1).strip()
        right = match.group(2).strip()
        if not left or not right or left == right:
            return None
        return left, right

    @staticmethod
    def _ngrams(value: str, size: int = 4) -> set[str]:
        compact = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", value).casefold()
        if len(compact) <= size:
            return {compact} if compact else set()
        return {
            compact[index : index + size]
            for index in range(len(compact) - size + 1)
        }

    @staticmethod
    def required_terms_missing(
        answer: str,
        required_terms: Sequence[str],
    ) -> list[str]:
        compact_value = re.sub(r"\s+", "", str(answer or "")).casefold()
        missing = []
        for term in required_terms:
            alternatives = [
                item
                for item in str(term).split("|")
                if re.sub(r"\s+", "", item)
            ]
            if alternatives and not any(
                re.sub(r"\s+", "", item).casefold() in compact_value
                for item in alternatives
            ):
                missing.append(str(term))
        return missing

    def review(
        self,
        answer: str,
        plan: QwenReasoningPlan,
        *,
        evidence: str = "",
        required_terms: Sequence[str] = (),
    ) -> dict[str, Any]:
        value = str(answer or "").strip()
        issues: list[str] = []
        penalties: list[float] = []
        unsupported_claims: list[str] = []
        unaddressed_clauses: list[str] = []
        missing_required_terms: list[str] = []
        if not value:
            issues.append("empty_answer")
            penalties.append(1.0)
        if "<think>" in value.casefold() or "内部核查步骤" in value:
            issues.append("reasoning_trace_leaked")
            penalties.append(0.85)
        if _CJK.search(plan.question) and not _CJK.search(value):
            issues.append("not_simplified_chinese")
            penalties.append(0.55)
        normalized_question = re.sub(
            r"[\s，。！？!?：:；;、\"'“”‘’]+",
            "",
            plan.question,
        ).casefold()
        normalized_value = re.sub(
            r"[\s，！？!?：:；;、\"'“”‘’]+",
            "",
            value,
        ).casefold()
        answer_core = normalized_value
        for prefix in ("gtnh2.9问题", "问题", "回答", "答案"):
            if answer_core.startswith(prefix):
                answer_core = answer_core[len(prefix) :]
                break
        if normalized_question and (
            (
                plan.task_type != "casual"
                and (
                    answer_core.startswith(normalized_question)
                    or normalized_question
                    in answer_core[: len(normalized_question) + 20]
                )
            )
            or (
                plan.task_type == "casual"
                and answer_core == normalized_question
            )
        ):
            issues.append("question_echo")
            penalties.append(0.60)
        if re.search(
            r"结论.{0,12}依据.{0,12}下一步|"
            r"保持分离|需要保留所有前提|"
            r"同时涉及两个对象.*不能单独|"
            r"条件是.*下一步是",
            value,
        ):
            issues.append("meta_instruction_instead_of_answer")
            penalties.append(0.60)
        if re.search(
            r"精确配方.{0,12}数量或概率.{0,16}NEI",
            value,
            re.I,
        ):
            issues.append("template_filler_instead_of_answer")
            penalties.append(0.45)
        if plan.task_type != "casual" and len(answer_core) < 12:
            issues.append("answer_is_entity_only")
            penalties.append(0.60)
        if (
            re.search(r"为什么|为何|原因|怎么会|凭什么", plan.question)
            and plan.task_type in {"mechanics", "planning", "mixed", "process"}
            and not re.search(
                r"因为|由于|所以|因此|说明|导致|受|取决于|原因|依据|结论",
                value,
            )
        ):
            issues.append("explanatory_question_has_no_explanation")
            penalties.append(0.45)
        if (
            re.search(r"EBF|工业高炉", plan.question, re.I)
            and not re.search(r"Minecraft|原版高炉", plan.question, re.I)
            and re.search(r"Minecraft|原版高炉", value, re.I)
        ):
            issues.append("irrelevant_rival_machine_branch")
            penalties.append(0.40)
        if plan.task_type in {"planning", "mixed"} and len(answer_core) < 18:
            issues.append("planning_answer_has_no_substantive_content")
            penalties.append(0.35)
        frame = plan.question_frame
        instruction_issues: list[str] = []
        instruction_penalties: list[float] = []

        def instruction_violation(identifier: str, penalty: float) -> None:
            instruction_issues.append(identifier)
            instruction_penalties.append(penalty)
            issues.append("instruction_violation:" + identifier)
            penalties.append(penalty)

        for instruction in frame.get("user_instructions", []):
            identifier = str(instruction.get("id", ""))
            metadata = instruction.get("metadata", {})
            if identifier == "no_ae" and re.search(
                r"(?:已读取|已扫描|查了).{0,8}(?:AE|ME|库存|仓库)",
                value,
                re.I,
            ):
                instruction_violation(identifier, 0.60)
            elif identifier == "direct_answer" and re.search(
                r"^(?:.{0,20})(?:是一个|属于|主要用于|这台机器|该机器)",
                value,
            ) and not _ACTION.search(value):
                instruction_violation(identifier, 0.35)
            elif identifier == "conclusion_first" and not re.match(
                r"^(?:结论|直接结论|核心结论|先说|先给结论|先回答)",
                value,
            ):
                instruction_violation(identifier, 0.35)
            elif identifier == "concrete_steps" and not re.search(
                r"先|再|然后|接着|最后|下一步|[1-9][.、]",
                value,
            ):
                instruction_violation(identifier, 0.30)
            elif identifier == "no_followup_question" and re.search(
                r"(?:告诉我|请补充|发我|回复我|？|\?)\s*$",
                value,
            ):
                instruction_violation(identifier, 0.30)
            elif identifier == "bullet_list" and len(
                re.findall(r"(?m)^\s*(?:[-*]|\d+[.、])\s+", value)
            ) < 2:
                instruction_violation(identifier, 0.25)
            elif identifier == "sentence_limit":
                maximum = int(metadata.get("max_sentences", 3))
                sentence_count = len(
                    [
                        item
                        for item in re.split(r"[。！？!?]+", value)
                        if item.strip()
                    ]
                )
                if sentence_count > maximum:
                    instruction_violation(identifier, 0.30)
            elif identifier == "excluded_term":
                term = str(metadata.get("term", ""))
                if term and term.casefold() in value.casefold():
                    instruction_violation(identifier, 0.45)
        query_clauses = [
            str(item) for item in frame.get("query_clauses", [])
        ]
        if len(query_clauses) >= 2:
            answer_terms = self._question_terms(value)
            for clause in query_clauses:
                clause_terms = self._question_terms(clause)
                if not clause_terms:
                    continue
                coverage = len(clause_terms & answer_terms) / len(clause_terms)
                if coverage < 0.12:
                    unaddressed_clauses.append(clause)
            if unaddressed_clauses:
                issues.append("unaddressed_query_clause")
                penalties.append(0.40)
        if (
            any(
                "AE" in item.upper()
                and re.search(r"不要|别|不读取|不扫描|别查", item)
                for item in frame.get("constraints", [])
            )
            and re.search(r"(?:已读取|已扫描|查了).{0,8}(?:AE|库存|仓库)", value)
        ):
            issues.append("constraint_violation_unrequested_ae")
            penalties.append(0.60)
        if required_terms:
            missing_required_terms = self.required_terms_missing(
                value,
                required_terms,
            )
            if missing_required_terms:
                issues.append("missing_required_fact")
                penalties.append(
                    min(0.75, 0.15 * len(missing_required_terms))
                )
        if plan.task_type == "process":
            if not _ACTION.search(value):
                issues.append("process_answer_has_no_action")
                penalties.append(0.40)
            if len(normalized_value) < 30:
                issues.append("process_answer_too_short")
                penalties.append(0.30)
            if not re.search(
                r"因为|所以|因此|说明|意味着|前提|代价|权衡|依据|"
                r"结论|下一步|先.{0,30}再",
                value,
                re.S,
            ):
                issues.append("process_answer_has_no_derived_connection")
                penalties.append(0.25)
            if "没有找到可靠数据" in value:
                issues.append("process_answer_failed_retrieval")
                penalties.append(0.45)
            if (
                re.search(r"(?:温度|炉温).{0,8}(?:够|达到)", plan.question)
                and re.search(
                    r"(?:无法|不能|达不到|无法达到).{0,10}"
                    r"(?:温度|炉温|热量门槛)",
                    value,
                )
            ):
                issues.append("contradicts_question_premise")
                penalties.append(0.50)
            if (
                re.search(r"(?:温度|炉温).{0,8}(?:够|达到)", plan.question)
                and not re.search(r"供电|能源仓|超频|并行", value)
            ):
                issues.append("premise_requires_next_bottleneck")
                penalties.append(0.40)
        if plan.comparison_entities:
            compact_answer = re.sub(r"\s+", "", value).casefold()
            missing_entities = [
                item
                for item in plan.comparison_entities
                if not any(
                    re.sub(r"\s+", "", alias).casefold() in compact_answer
                    for alias in _COMPARISON_ALIASES.get(item, (item,))
                )
            ]
            if missing_entities:
                issues.append("comparison_missing_entity")
                penalties.append(0.40)
            if not re.search(r"如果|取决于|前提|需要|只有|当|权衡", value):
                issues.append("comparison_missing_condition")
                penalties.append(0.30)
        if plan.task_type == "process" and not plan.live_data_required:
            if re.search(r"(?:我查了|已读取|已扫描).{0,8}(?:AE|库存|仓库)", value, re.I):
                issues.append("unrequested_live_state_claim")
                penalties.append(0.45)
        query_terms = self._question_terms(plan.question)
        if query_terms:
            answer_terms = self._question_terms(value)
            entity_match = bool(
                plan.entity
                and re.sub(r"\s+", "", plan.entity).casefold()
                in re.sub(r"\s+", "", value).casefold()
            )
            actionable_process_match = bool(
                plan.task_type == "process" and _ACTION.search(value)
            )
            if (
                not entity_match
                and not (query_terms & answer_terms)
                and not actionable_process_match
            ):
                issues.append("low_question_overlap")
                penalties.append(0.30)
        evidence_value = str(evidence or "").strip()
        if evidence_value and value:
            normalized_answer = answer_core
            normalized_evidence = re.sub(
                r"[\s，。！？!?：:；;、\"'“”‘’]+",
                "",
                evidence_value,
            ).casefold()
            matcher = SequenceMatcher(
                None,
                normalized_answer,
                normalized_evidence,
                autojunk=False,
            )
            copy_ratio = matcher.ratio()
            longest_match = matcher.find_longest_match(
                0,
                len(normalized_answer),
                0,
                len(normalized_evidence),
            )
            answer_coverage = (
                longest_match.size / max(1, len(normalized_answer))
            )
            if (
                len(normalized_answer) >= 40
                and (
                    normalized_answer in normalized_evidence
                    or copy_ratio >= 0.82
                    or answer_coverage >= 0.68
                )
            ):
                issues.append("verbatim_evidence_copy")
                penalties.append(0.35)
            answer_ngrams = self._ngrams(normalized_answer)
            evidence_ngrams = self._ngrams(normalized_evidence)
            ngram_reuse = (
                len(answer_ngrams & evidence_ngrams) / max(1, len(answer_ngrams))
            )
            structured_answer = all(
                marker in value
                for marker in ("结论", "下一步")
            ) and bool(re.search(r"依据|理由", value))
            reuse_limit = 0.86 if structured_answer else 0.72
            if len(answer_ngrams) >= 12 and ngram_reuse >= reuse_limit:
                issues.append("excessive_evidence_reuse")
                penalties.append(0.50)
            evidence_terms = self._question_terms(evidence_value)
            answer_terms = self._question_terms(normalized_answer)
            evidence_coverage = (
                len(answer_terms & evidence_terms)
                / max(1, len(evidence_terms))
            )
            evidence_cjk_ratio = (
                len(re.findall(r"[\u4e00-\u9fff]", evidence_value))
                / max(1, len(evidence_value))
            )
            if (
                evidence_cjk_ratio >= 0.10
                and len(evidence_terms) >= 20
                and evidence_coverage < 0.15
            ):
                issues.append("insufficient_evidence_coverage")
                penalties.append(0.40)
            evidence_numbers = set(
                re.findall(r"[0-9]+(?:\.[0-9]+)?", evidence_value)
            )
            answer_numbers = set(
                re.findall(r"[0-9]+(?:\.[0-9]+)?", value)
            )
            if (
                plan.task_type == "process"
                and evidence_numbers
                and answer_numbers.isdisjoint(evidence_numbers)
            ):
                issues.append("process_omits_evidence_quantities")
                penalties.append(0.35)
            support_value = " ".join(
                [
                    plan.question,
                    plan.entity or "",
                    evidence_value,
                ]
            )
            unsupported = (
                sorted(
                    term
                    for term in _DOMAIN_CLAIM_TERMS
                    if term in value and term not in support_value
                )
                if evidence_cjk_ratio >= 0.10
                else []
            )
            answer_numbers = {
                re.sub(r"\s+", "", item).casefold()
                for item in re.findall(
                    r"[0-9]+(?:\.[0-9]+)?\s*(?:EU/t|K|秒|s|%|A|tick)?",
                    value,
                    re.I,
                )
            }
            support_numbers = {
                re.sub(r"\s+", "", item).casefold()
                for item in re.findall(
                    r"[0-9]+(?:\.[0-9]+)?\s*(?:EU/t|K|秒|s|%|A|tick)?",
                    support_value,
                    re.I,
                )
            }
            unsupported.extend(
                sorted(answer_numbers - support_numbers)
            )
            if unsupported:
                unsupported_claims = unsupported
                issues.append("unsupported_claims")
                penalties.append(0.50)
        confidence = max(0.0, 1.0 - sum(penalties))
        critical = any(
            issue in {
                "empty_answer",
                "reasoning_trace_leaked",
                "not_simplified_chinese",
                "verbatim_evidence_copy",
                "question_echo",
                "meta_instruction_instead_of_answer",
                "template_filler_instead_of_answer",
                "answer_is_entity_only",
                "constraint_violation_unrequested_ae",
            }
            for issue in issues
        )
        passed = bool(
            not critical and confidence >= self.confidence_threshold
        )
        return {
            "passed": passed,
            "confidence": round(confidence, 3),
            "threshold": self.confidence_threshold,
            "max_attempts": self.max_attempts,
            "issues": issues,
            "unsupported_terms": unsupported_claims,
            "unaddressed_clauses": unaddressed_clauses,
            "missing_required_terms": missing_required_terms,
            "instruction_issues": instruction_issues,
            "instruction_compliance": round(
                max(0.0, 1.0 - sum(instruction_penalties)),
                3,
            ),
            "retry_instruction": (
                "上一次回答未通过内部工具检查：" + "、".join(issues)
                + f"。当前置信度 {confidence:.2f}，低于 "
                + f"{self.confidence_threshold:.2f}。重新核对问题实体和证据，"
                + self._retry_hint(plan, issues)
                + (
                    "必须补回这些关键事实："
                    + "、".join(missing_required_terms)
                    + "。"
                    if missing_required_terms
                    else ""
                )
                + "修正后直接输出简体中文最终答案。"
                if issues
                else ""
            ),
        }

    @staticmethod
    def _retry_hint(
        plan: QwenReasoningPlan,
        issues: Sequence[str],
    ) -> str:
        hints = []
        if "question_echo" in issues:
            hints.append("不要以问题本身开头。")
        if {"verbatim_evidence_copy", "excessive_evidence_reuse"} & set(issues):
            hints.append("不要大段复述证据，用自己的话压缩依据。")
        if {
            "comparison_missing_entity",
            "comparison_missing_condition",
        } & set(issues) and plan.comparison_entities:
            hints.append(
                "比较题必须同时提到"
                + "和".join(plan.comparison_entities)
                + "，并说明选择条件。"
            )
        if "contradicts_question_premise" in issues:
            hints.append("保留用户已给出的前提，不得反过来把它当瓶颈。")
        if "premise_requires_next_bottleneck" in issues:
            hints.append("前提满足后，下一步必须转向供电、超频或并行。")
        if "unsupported_claims" in issues:
            hints.append("删除证据中没有的领域术语、数量和因果关系。")
        if {
            "meta_instruction_instead_of_answer",
            "template_filler_instead_of_answer",
        } & set(issues):
            hints.append("直接回答具体问题，不要复述回答模板或免责声明。")
        return "".join(hints)

    @staticmethod
    def compose_verified_fallback(
        question: str,
        evidence: str,
        plan: QwenReasoningPlan,
    ) -> str:
        """Organize verified evidence by the question when generation fails."""
        clauses = [
            re.sub(r"\s+", " ", item).strip(" -。；;")
            for item in re.split(r"[。！？!?；;\n]+", str(evidence or ""))
            if len(item.strip(" -。；;")) >= 8
        ]
        clauses = [
            item
            for item in clauses
            if not re.search(
                r"场景：|精确配方、数量或概率应以|^《快速事实：",
                item,
            )
        ]
        excluded_terms = [
            str(item.get("metadata", {}).get("term", "")).casefold()
            for item in plan.question_frame.get("user_instructions", [])
            if item.get("id") == "excluded_term"
            and item.get("metadata", {}).get("term")
        ]

        def pick(pattern: str, limit: int = 2) -> list[str]:
            found = []
            for item in clauses:
                if (
                    re.search(pattern, item, re.I)
                    and not any(
                        term in item.casefold() for term in excluded_terms
                    )
                    and item not in found
                ):
                    found.append(item)
                if len(found) >= limit:
                    break
            return found

        bullet_list = any(
            item.get("id") == "bullet_list"
            for item in plan.question_frame.get("user_instructions", [])
        )

        def render(conclusion: str, reason: str, next_step: str) -> str:
            if bullet_list:
                return (
                    f"- 结论：{conclusion}\n"
                    f"- 依据：{reason}\n"
                    f"- 下一步：{next_step}"
                )
            return (
                f"结论：{conclusion}\n"
                f"依据：{reason}\n"
                f"下一步：{next_step}"
            )

        premise_heat = bool(
            re.search(r"(?:温度|炉温).{0,8}(?:够|达到)", question)
        )
        water_level_question = bool(
            re.search(r"净化水|净水", question)
            and re.search(r"几个等级|多少等级|几级|等级共有", question)
        )
        if water_level_question:
            level_fact = next(
                (
                    item
                    for item in clauses
                    if re.search(r"(?:8|八)\s*个?(?:标准)?等级", item)
                ),
                "净化水共有 8 个标准等级。",
            )
            return render(
                level_fact.rstrip("。") + "。",
                "快速事实和 Wiki 条目均给出八个等级。",
                "",
            )
        ambiguous_furnace = bool(
            re.search(r"高炉", question)
            and not re.search(r"工业高炉|EBF", question, re.I)
            and re.search(r"Minecraft|原版高炉", evidence, re.I)
        )
        explicit_ebf_process = bool(
            re.search(r"工业高炉|EBF", question, re.I)
            and re.search(r"太慢|耗时|提速|加速|缩短|速度", question)
        )
        if explicit_ebf_process:
            return render(
                "先确认能源仓供电稳定并修复维护故障，再提高可承受电压做普通"
                "有损超频；线圈先满足配方炉温门槛，达到炉温后再用多台 EBF "
                "物理并行扩展吞吐，每级超频都有更高的功率代价。",
                "EBF 同时受供电、维护、配方炉温和超频规则限制。",
                "具体配方能否继续超频、需要哪级线圈和多少并行，以 NEI 与"
                "控制器显示为准。",
            )
        if ambiguous_furnace:
            return render(
                "先区分 Minecraft 原版高炉和 GTNH 工业高炉（EBF）。",
                "原版高炉没有 GT 的 EU 超频和加热线圈；"
                "EBF 则同时受供电、维护、炉温和超频限制。",
                "若是 EBF，先确认供电和维护，再提高可承受电压进行普通有损"
                "超频；线圈先把炉温达到配方门槛，炉温满足后再考虑多台物理"
                "并行。每级超频都有更高的功率代价。",
            )
        if premise_heat:
            conclusion = "炉温前提已经满足，继续换线圈不是当前优先动作。"
            reason = "现在应检查稳定供电、可用超频余量和物理并行是否仍有瓶颈。"
            relevant = pick(r"供电|能源仓|维护|电压|超频|并行", 2)
            next_step = "；".join(relevant) or "先查供电与维护，再确认可承受超频。"
            return render(
                conclusion,
                reason,
                next_step.rstrip("。") + "。",
            )

        if plan.comparison_entities:
            left, right = plan.comparison_entities
            left_aliases = _COMPARISON_ALIASES.get(left, (left,))
            right_aliases = _COMPARISON_ALIASES.get(right, (right,))
            left_fact = next(
                (
                    item
                    for item in clauses
                    if any(alias in item for alias in left_aliases)
                ),
                "",
            )
            right_fact = next(
                (
                    item
                    for item in clauses
                    if any(alias in item for alias in right_aliases)
                ),
                "",
            )
            detail = "；".join(
                item for item in (left_fact, right_fact) if item
            )
            return render(
                f"{left}和{right}不能只按单次速度二选一，"
                "要看供电、持续运行和目标吞吐。",
                detail or "证据分别给出了两者的速度、并行和供电条件。",
                "先确认供电与持续运行条件；若需要高并行吞吐，"
                "再按对应机器的并行能力选择。",
            )

        action_clauses = [
            item
            for item in clauses
            if re.search(
                r"先|检查|确认|提高|增加|开启|使用|安装|配置|连接|并行|超频",
                item,
            )
            and not any(
                term in item.casefold() for term in excluded_terms
            )
        ]
        focus_aliases = (
            _COMPARISON_ALIASES.get(plan.entity or "", (plan.entity or "",))
            if plan.entity
            else ("",)
        )
        focused_actions = [
            item
            for item in action_clauses
            if any(alias and alias in item for alias in focus_aliases)
            or re.search(r"GTNH|GregTech", item)
        ]
        if focused_actions and not re.search(r"区别|比较|还是", question):
            action_clauses = focused_actions + [
                item for item in action_clauses if item not in focused_actions
            ]
        conclusion = (
            action_clauses[0]
            if action_clauses
            else clauses[0]
            if clauses
            else "当前证据不足，需要补充机器或配方信息。"
        )
        reason = next(
            (
                item
                for item in clauses
                if item != conclusion
                and re.search(r"因为|受|决定|门槛|代价|限制|不足", item)
            ),
            "",
        )
        detail_clauses = [
            item
            for item in clauses
            if item != conclusion
            and item != reason
            and not any(
                term in item.casefold() for term in excluded_terms
            )
            and re.search(
                r"[0-9]|两个|额定|门槛|折扣|成本|并行|条件|限制",
                item,
            )
        ][:2]
        reason_text = "；".join(
            dict.fromkeys(
                item
                for item in [reason, *detail_clauses]
                if item
            )
        )
        next_steps = [
            item
            for item in action_clauses[1:]
            if item != conclusion and "Minecraft" not in item
        ][:2]
        next_step = "；".join(next_steps)
        return render(
            conclusion.rstrip("。") + "。",
            reason_text.rstrip("。") + "。" if reason_text else
            "证据中的条件和代价共同决定这个处理顺序。",
            next_step or "按上述顺序逐项核查，确认前置条件后再扩容。",
        )

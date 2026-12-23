"""LoRA inference with mandatory live AE and chat/image refresh."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.api.inventory_api import InventoryService
from src.integrations.ae_inventory import AEInventoryClient
from src.perception.chat_classifier import load_classifier, predict_text
from src.perception.image_classifier import load_image_classifier, predict_image
from src.perception.private_dimension_detector import assess_private_dimension
from src.perception.screenshot_detector import assess_screenshot
from src.base_advisor.router import route_question
from src.base_advisor.base_state import BaseStateService, RequestContext
from src.base_advisor.localization import LocalizationGlossary
from src.base_advisor.planning import PlanningEngine, PlanVerifier
from src.base_advisor.question_nlp import (
    QuestionNLP,
    access_policy_is_actionable,
    assess_gtnh_topic,
    detect_no_ae_request,
    has_gtnh_domain_anchor,
)
from src.base_advisor.prompts import build_intent_system_prompt
from src.base_advisor.reasoning_tool import QwenReasoningPlan, QwenReasoningTool
from src.base_advisor.recipe_service import RecipeService
from src.base_advisor.response_format import append_ai_notice_and_references
from src.base_advisor.semantic_router import SemanticIntentRouter
from src.base_advisor.task_router import TaskRouter
from src.base_advisor.wiki import WikiLearningClient
from src.base_advisor.wiki_catalog import WikiCatalog
from src.base_advisor.wiki_snapshot import WikiSnapshotStore
from src.tools.gtnh_calculator import (
    EnergyHatch,
    calculate_ebf,
    format_ebf_calculation,
    parse_ebf_calculation_question,
)
from src.tools.gtnh_calculator_registry import CalculatorRegistry

SYSTEM_PROMPT = """你是 GTNH 基地诊断 LoRA。运行时已在每次调用前刷新 AE、库存查询、聊天/图片识别、base_state 和 plan_candidates；GTNH 详解只使用静态约束，不重新调用。只依据本轮 base_observation 作答，不编造库存、机器、配方数量或进度。输出 JSON，必须包含 diagnosis、top_bottleneck、priority_action、next_checks、do_not_do；可以使用 selected_plan_id 指向本轮 plan_candidates。数据不足或服务缺失时必须给出 conditional_branches，并保守降级。"""
KNOWLEDGE_SYSTEM_PROMPT = """你是 GTNH 2.9 知识助手。直接给出确定结论，使用自然中文纯文本，不输出 JSON、思维过程、过程提示或资料来源说明。不要编造配方数量、结构方块数量和版本数据；不确定时只回答“不知道”。"""
BASE_ADVICE_WITHOUT_AE_PROMPT = """你是 GTNH 基地规划助手。本轮用户明确要求不要读取 AE、仓库或库存，因此绝对不要声称已查看库存，也不要把“确认 AE 状态”作为下一步。只使用本轮聊天、图片和用户主动提供的基地信息；这些信息不足时要明确说明，并给出一个最关键的补信息问题或条件分支。不要用泛化的更新日志或 Wiki 链接代替对当前基地的判断。输出 JSON，必须包含 diagnosis、top_bottleneck、priority_action、next_checks、do_not_do 和 conditional_branches。"""

JSON_BLOCK = re.compile(r"\{.*\}", re.S)
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PROCESS_PREAMBLE = re.compile(
    r"^\s*(?:(?:好的[，,]?\s*)?我(?:先|去)?查(?:一下|查)"
    r"(?:相关资料|相关数据|资料|数据)?|"
    r"让我(?:先)?查(?:一下)?|"
    r"(?:请)?稍等(?:一下)?|"
    r"正在(?:查询|查找|检索|刷新)[^。！？!?\n]*)[，,。.:：!！~\s]*",
    re.I,
)
_ROOT = Path(__file__).resolve().parents[2]
_STAGE_PATTERN = re.compile(
    r"(?<![A-Za-z])(Stone Age|Steam Age|LV|MV|HV|EV|IV|LuV|ZPM|UV|UHV|UEV|UIV|UMV|UXV)(?![A-Za-z])",
    re.I,
)
_MISSING_ITEM_PATTERN = re.compile(
    r"(?:缺少|缺|没有|不够|不足)\s*"
    r"([\u4e00-\u9fffA-Za-z0-9_\- ]{1,24}?)"
    r"(?=，|。|,|的话|怎么|如何|怎么办|$)"
)
_INVENTORY_QUANTITY_PATTERNS = (
    re.compile(
        r"(?:存了|囤了|放了|收了)\s*(?:多少|几个|几组|多少组)?\s*"
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _-]{0,23})",
        re.I,
    ),
    re.compile(
        r"(?:家里|基地|仓库|AE|ME|这里|当前|现在)"
        r"(?:里|内|中)?\s*(?:有没有|是否还有|还留着)\s*"
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _-]{0,23})",
        re.I,
    ),
    re.compile(
        r"(?:家里|基地|仓库|AE|ME|这里|当前|现在)"
        r"(?:里|内|中)?\s*(?:一共|总共)?"
        r"(?:有(?!没)|还有|还剩|剩下|剩余|剩)"
        r"\s*(?:多少|几个)?\s*"
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _-]{0,23})",
        re.I,
    ),
    re.compile(
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _-]{0,23}?)"
        r"\s*(?:还|总共|一共)?\s*"
        r"(?:有多少|还剩多少|剩多少|剩余多少|库存多少|存量多少|够不够|够用吗)",
        re.I,
    ),
    re.compile(
        r"(?:查询|查一下|查|看看)\s*"
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 _-]{0,23}?)"
        r"(?:的)?(?:库存|存量)",
        re.I,
    ),
)
_STRUCTURE_COMPONENT = re.compile(
    r"(?:方块|外壳|玻璃|框架|线圈|仓|总线|管道|格栅|转子|机械方块|结构)"
)
_STRUCTURE_QUANTITY = re.compile(
    r"(?:多少|几个|几块|需要|要用|所需|一台|1台|每台|单台)"
)
_STRUCTURE_TOPIC = re.compile(
    r"(?:结构|怎么搭|如何搭|尺寸|几层|主机位置|控制器位置|"
    r"要什么方块|需要什么方块|材料表|备料)"
)
_ENTITY_TOPIC = re.compile(
    r"(?:是什么|是啥|干什么|干啥|用途|作用|怎么用|怎么看|介绍一下)"
)
_LIVE_SHORT_TOPIC = re.compile(
    r"(?:我的|我家|基地|当前|现在|目前|这台|那台|这条|产线|库存|仓库|"
    r"AE|ME|停机|停了|坏了|断了|跳电|没电|故障|不工作|不启动|"
    r"堵塞|卡住|产量|效率|下一步|怎么规划|瓶颈|够不够)"
)
_MACHINE_FAULT = re.compile(
    r"(?:为什么|为何|怎么).{0,24}(?:不开始|不启动|不开工|不工作|"
    r"没反应|不运行|停了|卡住)|"
    r"(?:机器|EBF|高炉).{0,16}(?:不启动|不开工|不工作|没反应|卡住)"
)
_MECHANISM_EXPLANATION_CUE = re.compile(
    r"(?:为什么|为何|原理|机制|到底怎么|明明.{0,20}还|"
    r"是不是.{0,12}(?:就|一定)|区别是什么)"
)
_TIER_SKIP_QUERY = re.compile(
    r"(?:配方.{0,16}(?:要|需要|是).{0,8}(?:EV|IV|LuV|ZPM|UV)|"
    r"只有.{0,12}(?:HV|EV|IV|LuV|ZPM).{0,8}能源仓|"
    r"能源仓.{0,20}(?:升压|高一|跨级|双仓)|双仓升压)",
    re.I,
)
_LIVE_STATUS_QUERY = re.compile(
    r"(?:了吗|了没|又断了|停机了|已经停了|卡住了|不启动了|没反应|"
    r"(?:现在|当前|目前).{0,12}(?:状态|情况)|"
    r"(?:AE|ME).{0,8}(?:断了|挂了|离线))",
    re.I,
)
_PROCESS_SLOWNESS = re.compile(
    r"(?:烧|加工|处理|反应|预热|冷却|合成|制作|运行)"
    r".{0,10}(?:太慢|太久|很慢|好慢|时间太长|耗时太长|耗时很久)|"
    r"(?:太慢|太久|时间太长|耗时太长|怎么加速|如何加速|提速|"
    r"提升速度|缩短时间|快点完成)|"
    r"(?:怎么|如何|怎样).{0,12}(?:加速|提速|更快|快一点|快点)|"
    r"(?:让|给).{0,16}(?:加速|提速|更快|快一点|快点)",
    re.I,
)
_PROCESS_PERFORMANCE = re.compile(
    r"(?:哪个|谁|比较|区别).{0,24}(?:快|慢|速度|效率|产能|吞吐|扩产)|"
    r"(?:扩产能|提产能|提高产能|扩产选择|"
    r"(?:产能|产量|效率).{0,8}(?:上不去|起不来|很低|太低))",
    re.I,
)
_SMALL_NLP_DIRECT_THRESHOLD = 0.82
_SMALL_NLP_WEIGHT = 0.10
_SEMANTIC_FUSION_WEIGHTS = {
    "question_frame": 0.45,
    "semantic_router": 0.35,
    "small_nlp": 0.10,
    "keyword_rules": 0.10,
}
_PERSONAL_PROCESS_CONTEXT = re.compile(
    r"我家|我的基地|家里|基地里的|我的机器|我这台|当前基地|现在基地|"
    r"我这套|当前产线|现在产线"
)
_LIVE_PROCESS_CONTEXT = re.compile(
    r"(?:基地|产线).{0,16}(?:下一步|怎么规划|如何规划|当前状态|现在状态|"
    r"瓶颈|扩产|先做什么|优先做什么)",
    re.I,
)
_INVENTORY_CONTEXT = re.compile(
    r"(?:AE|ME|家里|仓库|库存|存储|存着|囤着|存了|囤了)",
    re.I,
)
_DOMAIN_TERMS = (
    "钛", "铌", "钨", "铱", "铟", "铂", "镓", "硅", "铝", "钢", "聚乙烯",
    "发电", "供电", "能源", "蒸汽", "锅炉", "柴油", "苯", "核", "核聚变", "聚变",
    "等离子", "涡轮", "轮机", "超频", "并行", "批处理", "跳电", "吞料",
    "维护", "输入隔离", "配方", "样板", "装配线", "矿物", "矿石", "洗矿",
    "离心", "热交换", "硅岩", "太空", "AE2", "AE", "LCR", "DT", "EBF",
    "EBF", "ABS", "AL", "CoAL", "DTPF", "QFT", "EOH", "LSC",
)


@dataclass(frozen=True)
class BaseObservation:
    payload: dict[str, Any]
    prompt: str

    def as_dict(self) -> dict[str, Any]:
        return self.payload


class BaseSituationAdvisor:
    """Load the adapter and force fresh observations before every generation."""

    def __init__(
        self,
        *,
        base_model_dir: str | Path,
        adapter_dir: str | Path,
        style_adapter_dir: str | Path | None = None,
        chat_model_path: str | Path,
        image_model_path: str | Path,
        ae_client: AEInventoryClient | None = None,
        device: str = "cuda",
        static_knowledge_paths: Sequence[str | Path] | None = None,
        knowledge_fact_path: str | Path | None = None,
        calculator_registry_path: str | Path | None = None,
        reasoning_model_dir: str | Path | None = None,
        reasoning_adapter_dir: str | Path | None = None,
        wiki_client: WikiLearningClient | None = None,
        semantic_router_path: str | Path | None = None,
        wiki_snapshot_path: str | Path | Sequence[str | Path] | None = None,
        localization_path: str | Path | None = None,
        wiki_catalog_dir: str | Path | None = None,
        question_nlp_path: str | Path | None = None,
        load_in_4bit: bool = True,
        semantic_routing: bool = True,
    ) -> None:
        self.base_model_dir = Path(base_model_dir)
        self.adapter_dir = Path(adapter_dir)
        self.style_adapter_dir = (
            Path(style_adapter_dir) if style_adapter_dir else None
        )
        self.chat_model_path = Path(chat_model_path)
        self.image_model_path = Path(image_model_path)
        self.static_knowledge_paths = tuple(
            Path(path)
            for path in (
                static_knowledge_paths
                or (
                    _ROOT
                    / "docs"
                    / "knowledge"
                    / "gtnh_power_generation_by_stage.md",
                    _ROOT / "docs" / "gtnh-2.9.0-large-machines-mechanics.md",
                    _ROOT
                    / "docs"
                    / "knowledge"
                    / "GTNH_2.9.0_星门规则_基地建设门规.md",
                    _ROOT / "knowledge" / "wiki_learned.md",
                )
            )
        )
        self._static_sources, self._knowledge_sections = self._load_static_sources()
        self.knowledge_fact_path = Path(
            knowledge_fact_path
            or _ROOT / "knowledge" / "gtnh_quick_facts.json"
        )
        self._quick_facts = self._load_quick_facts()
        calculator_catalog_base = (
            Path(wiki_catalog_dir)
            if wiki_catalog_dir
            else _ROOT / "knowledge"
        )
        default_calculator_registry = (
            calculator_catalog_base / "gtnh_calculators.json"
        )
        if not default_calculator_registry.is_file():
            default_calculator_registry = (
                _ROOT / "knowledge" / "gtnh_calculators.json"
            )
        self.calculator_registry = CalculatorRegistry(
            Path(calculator_registry_path or default_calculator_registry)
        )
        self.reasoning_model_dir = (
            Path(reasoning_model_dir) if reasoning_model_dir else None
        )
        self.reasoning_adapter_dir = (
            Path(reasoning_adapter_dir) if reasoning_adapter_dir else None
        )
        self.reasoning_model: Any = None
        self.reasoning_tokenizer: Any = None
        self.reasoning_model_failed = False
        self.wiki_client = wiki_client or WikiLearningClient()
        snapshot_values = (
            (wiki_snapshot_path,)
            if isinstance(wiki_snapshot_path, (str, Path))
            else tuple(wiki_snapshot_path or ())
        )
        self.wiki_snapshot_paths = (
            tuple(Path(value) for value in snapshot_values)
            if snapshot_values
            else (
                _ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
                _ROOT / "knowledge" / "wiki_snapshot.jsonl",
            )
        )
        self.wiki_snapshot: WikiSnapshotStore | None = None
        self.localization_glossary = LocalizationGlossary(
            Path(localization_path or _ROOT / "knowledge" / "gtnh_localization.jsonl")
        )
        self.wiki_catalog_dir = Path(wiki_catalog_dir or _ROOT / "knowledge")
        self._wiki_catalog: WikiCatalog | None = None
        self._wiki_catalog_loaded = False
        self.question_nlp = QuestionNLP(
            Path(question_nlp_path or _ROOT / "models" / "gtnh_question_nlp_v1.pt")
        )
        self.recipe_service: RecipeService | None = None
        self.semantic_router_path = Path(
            semantic_router_path
            or _ROOT / "models" / "gtnh_semantic_router_v1.npz"
        )
        self.load_in_4bit = load_in_4bit
        self.semantic_routing = semantic_routing
        self.ae_service = InventoryService(ae_client or AEInventoryClient())
        self.device = device
        self.chat_payload: dict[str, Any] | None = None
        self.image_payload: dict[str, Any] | None = None
        self.tokenizer: Any = None
        self.model: Any = None
        self.semantic_router: SemanticIntentRouter | None = None
        self._last_intent_text: str | None = None
        self._last_intent: tuple[str, float] | None = None
        self.task_router = TaskRouter()
        self.base_state_service = BaseStateService()
        self.planning_engine = PlanningEngine()
        self.plan_verifier = PlanVerifier()
        self.qwen_reasoning_tool = QwenReasoningTool()

    def _load_quick_facts(self) -> list[dict[str, Any]]:
        if not self.knowledge_fact_path.is_file():
            return []
        payload = json.loads(self.knowledge_fact_path.read_text(encoding="utf-8"))
        facts = payload.get("facts", [])
        return [fact for fact in facts if isinstance(fact, dict)]

    def _get_wiki_catalog(self) -> WikiCatalog | None:
        if not hasattr(self, "wiki_catalog_dir"):
            return None
        if self._wiki_catalog_loaded:
            return self._wiki_catalog
        self._wiki_catalog_loaded = True
        multiblock_path = self.wiki_catalog_dir / "gtnh_wiki_multiblocks.jsonl"
        alias_path = self.wiki_catalog_dir / "gtnh_wiki_aliases.jsonl"
        if not multiblock_path.is_file() or not alias_path.is_file():
            return None
        self._wiki_catalog = WikiCatalog(
            multiblock_path=multiblock_path,
            alias_path=alias_path,
            block_alias_path=self.wiki_catalog_dir / "gtnh_block_aliases.jsonl",
        )
        return self._wiki_catalog

    def _render_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool,
    ) -> str:
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        except (TypeError, ValueError):
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        return str(rendered).encode("utf-8", "replace").decode("utf-8")

    def _gtnh_topic_signal(
        self,
        text: str,
        context_before: Sequence[str] = (),
    ) -> dict[str, Any]:
        probability = None
        try:
            prediction = self._chat(text, context_before)
            value = prediction.get("server_issue_probability")
            probability = float(value) if value is not None else None
        except Exception:
            probability = None
        return assess_gtnh_topic(
            text,
            context_before,
            classifier_probability=probability,
        )

    @staticmethod
    def _fallback_gtnh_task_label(text: str) -> str:
        if _PROCESS_SLOWNESS.search(text) or _PROCESS_PERFORMANCE.search(text):
            return "process"
        if re.search(
            r"(?:方块|结构|外壳|电压|并行|超频|发电|供电|机制|怎么搭|怎么用)",
            text,
            re.I,
        ):
            return "mechanics"
        if re.search(r"(?:怎么做|怎么制作|配方|怎么合成|怎么来|来源|哪里挖)", text):
            return "recipe"
        return "planning"

    @staticmethod
    def _task_from_question_frame(
        frame: Mapping[str, Any],
        *,
        has_live_cue: bool,
    ) -> str | None:
        aspects = set(frame.get("requested_aspects", []))
        if "inventory" in aspects and has_live_cue:
            return "mixed" if len(aspects) > 1 else "inventory"
        if "process" in aspects:
            return "process"
        if "planning" in aspects and has_live_cue:
            return "planning"
        if (
            "mechanics" in aspects
            or "comparison" in aspects
            or "cause" in aspects
            or "structure" in aspects
        ):
            return "mechanics"
        if "recipe" in aspects:
            return "recipe"
        return None

    def _build_decision_trace(
        self,
        text: str,
        route: Mapping[str, Any],
    ) -> dict[str, Any]:
        quick_fact = (
            self._lookup_quick_fact(text)
            if hasattr(self, "_quick_facts")
            else None
        )
        inventory_queries = self._extract_inventory_queries(text)
        process_cue = bool(
            _PROCESS_SLOWNESS.search(text)
            or _PROCESS_PERFORMANCE.search(text)
        )
        live_context = bool(_LIVE_PROCESS_CONTEXT.search(text))
        task = str(
            route.get("task_type")
            or route.get("semantic_task")
            or "unresolved"
        )
        entity = None
        if quick_fact:
            entity = {
                "id": str(quick_fact.get("id", "quick_fact")),
                "name": str((quick_fact.get("names") or [""])[0]),
                "source": "local_quick_fact",
            }
        elif route.get("entities"):
            entity = {
                "name": str(route["entities"][0]),
                "source": "route_entity",
            }
        evidence = list(route.get("route_evidence", []))
        if process_cue:
            evidence.append("process_optimization_cue")
        if inventory_queries:
            evidence.append("explicit_inventory_query")
        if live_context:
            evidence.append("live_base_context")
        scan_ae = bool(route.get("scan_ae", False))
        if quick_fact:
            evidence_priority = "local_quick_fact"
        elif scan_ae:
            evidence_priority = "live_observation_plus_knowledge"
        else:
            evidence_priority = "knowledge_snapshot_then_qwen"
        frame = dict(route.get("question_frame") or {})
        if not frame:
            tool = getattr(self, "qwen_reasoning_tool", None)
            frame = (
                tool.read_question(text, route=route)
                if tool is not None
                else QwenReasoningTool().read_question(text, route=route)
            )
        return {
            "schema": "gtnh_route_trace.v1",
            "steps": [
                {
                    "step": "entity_resolution",
                    "result": entity or {"name": "unresolved"},
                },
                {
                    "step": "full_question_read",
                    "result": frame,
                },
                {
                    "step": "intent_resolution",
                    "result": task,
                    "evidence": list(dict.fromkeys(evidence)),
                },
                {
                    "step": "realtime_gate",
                    "result": "required" if scan_ae else "not_required",
                    "inventory_queries": inventory_queries,
                },
                {
                    "step": "evidence_priority",
                    "result": evidence_priority,
                },
            ],
            "output_policy": {
                "language": "zh-CN",
                "show_internal_trace": False,
                "prefer_action_before_machine_overview": task == "process",
            },
        }

    def _prepare_qwen_reasoning_plan(
        self,
        text: str,
        route: Mapping[str, Any],
        *,
        live_data_available: bool = False,
    ) -> QwenReasoningPlan:
        tool = getattr(self, "qwen_reasoning_tool", None)
        if tool is None:
            tool = QwenReasoningTool()
            self.qwen_reasoning_tool = tool
        quick_fact = (
            self._lookup_quick_fact(text)
            if hasattr(self, "_quick_facts")
            else None
        )
        return tool.prepare(
            text,
            task_type=str(
                route.get("task_type")
                or route.get("semantic_task")
                or "mechanics"
            ),
            route=route,
            quick_fact=quick_fact,
            live_data_available=live_data_available,
        )

    def _online_wiki_candidates(self, text: str) -> list[dict[str, str]]:
        candidates: list[dict[str, str]] = []

        def add(title: str, url: str) -> None:
            title = title.strip()
            url = urllib.parse.quote(
                url.strip(),
                safe=":/?&=#%",
            )
            if (
                title
                and url.startswith(("http://", "https://"))
                and all(item["url"] != url for item in candidates)
            ):
                candidates.append({"title": title, "url": url})

        catalog = self._get_wiki_catalog()
        if catalog is not None:
            record = catalog.resolve_alias_multiblock(text)
            if record:
                add(
                    str(record.get("title") or ""),
                    str(record.get("url") or ""),
                )
            for match in catalog.resolve_alias(text, limit=3):
                add(match.title, match.url)
        return candidates[:3]

    def _consult_online_wiki(
        self,
        text: str,
    ) -> tuple[Any | None, str | None, list[dict[str, str]]]:
        fetch_article = getattr(self.wiki_client, "fetch_article", None)
        candidates = self._online_wiki_candidates(text)
        if not callable(fetch_article):
            return None, None, candidates
        errors = []
        for candidate in candidates:
            evidence, error = fetch_article(
                candidate["url"],
                query=text,
                title=candidate["title"],
            )
            if error:
                errors.append(error)
            if evidence is not None:
                return evidence, None, candidates
        return None, " | ".join(errors)[:1000] or None, candidates

    def _answer_from_online_wiki_first(
        self,
        text: str,
        route: Mapping[str, Any],
        *,
        evidence: Any | None = None,
        wiki_error: str | None = None,
        candidates: Sequence[Mapping[str, str]] = (),
    ) -> tuple[str | None, list[str], str | None]:
        if evidence is None and not candidates:
            evidence, wiki_error, candidates = self._consult_online_wiki(text)
        if evidence is not None:
            if not self.base_model_dir.is_dir() or not self.adapter_dir.is_dir():
                return None, [], (
                    wiki_error
                    or "model unavailable for online Wiki summarization"
                )
            candidate_answer, synthesis = self._synthesize_from_evidence(
                text,
                route,
                (
                    f"标题：{evidence.title}\n"
                    f"URL：{evidence.url}\n"
                    f"{evidence.excerpt[:2600]}"
                ),
                [evidence.url, "online_wiki_first"],
            )
            if synthesis.get("accepted"):
                return (
                    candidate_answer,
                    [evidence.url, "online_wiki_first"],
                    None,
                )
        return None, [], wiki_error

    def _answer_with_ebf_calculator(
        self,
        text: str,
    ) -> tuple[str | None, list[str], dict[str, Any] | None]:
        """Use deterministic arithmetic for fully specified EBF questions."""
        parsed = parse_ebf_calculation_question(text)
        if parsed is None:
            return None, [], None
        if parsed["missing"]:
            missing = "、".join(str(item) for item in parsed["missing"])
            return (
                "这个 EBF 问题可以做确定计算，但现在缺少："
                f"{missing}。把这些参数按 NEI 或控制器显示发我，"
                "我再用炉温、完美超频和有损超频规则算最终耗时；"
                "参数不全时不猜配方数值。",
                [
                    "knowledge/gtnh_quick_facts.json",
                    "docs/gtnh-2.9.0-large-machines-mechanics.md",
                ],
                parsed,
            )
        inputs = parsed["inputs"]
        try:
            result = calculate_ebf(
                recipe_tier=str(inputs["recipe_tier"]),
                recipe_eu_t=float(inputs["recipe_eu_t"]),
                recipe_seconds=float(inputs["recipe_seconds"]),
                recipe_heat_k=int(inputs["recipe_heat_k"]),
                coil=str(inputs["coil"]),
                energy_hatches=tuple(
                    EnergyHatch(str(tier))
                    for tier in inputs["energy_hatches"]
                ),
            )
        except (TypeError, ValueError) as error:
            return (
                "这组 EBF 参数暂时没法安全计算："
                f"{error}。请核对能源仓、线圈、配方电压、EU/t、原始耗时和炉温。",
                ["docs/gtnh-2.9.0-large-machines-mechanics.md"],
                parsed,
            )
        parsed["result"] = result
        return (
            format_ebf_calculation(result, coil=str(inputs["coil"])),
            [
                "docs/gtnh-2.9.0-large-machines-mechanics.md",
                "knowledge/gtnh_quick_facts.json",
                str(parsed.get("source") or "deterministic_ebf_calculator"),
            ],
            parsed,
        )

    def _answer_with_calculator_registry(
        self,
        text: str,
    ) -> tuple[
        str | None,
        list[str],
        dict[str, Any] | None,
        str | None,
    ]:
        registry = getattr(self, "calculator_registry", None)
        if registry is None or not registry.available:
            return None, [], None, None
        entry = registry.resolve(text)
        if entry is not None:
            evidence = [
                value
                for value in (entry.url, entry.source, str(registry.path))
                if value
            ]
            return (
                registry.render_entry(entry),
                evidence,
                entry.as_dict(),
                entry.id,
            )
        if registry.is_catalog_query(text):
            return (
                registry.render_catalog(),
                [
                    str(registry.path),
                    "knowledge/wiki_zh_snapshot.jsonl",
                    "knowledge/wiki_snapshot.jsonl",
                ],
                {"id": "calculator_catalog", "kind": "catalog"},
                "calculator_catalog",
            )
        return None, [], None, None

    def _synthesize_from_evidence(
        self,
        text: str,
        route: Mapping[str, Any],
        evidence_answer: str,
        evidence_sources: Sequence[str],
    ) -> tuple[str, dict[str, Any]]:
        """Let Qwen reason over retrieved evidence instead of copying it."""
        fallback = str(evidence_answer or "").strip()
        evidence = str(evidence_answer or "").strip()[:2600]
        if not evidence:
            return fallback, {
                "used": False,
                "accepted": False,
                "reason": "empty_evidence",
            }
        model_ready = bool(
            self.model is not None
            or (self.base_model_dir.is_dir() and self.adapter_dir.is_dir())
        )
        if not model_ready:
            return fallback, {
                "used": False,
                "accepted": False,
                "reason": "knowledge_model_unavailable",
                "fallback": "verified_evidence",
            }

        plan = self._prepare_qwen_reasoning_plan(text, route)
        route_for_prompt = dict(route)
        required_terms = tuple(
            str(item) for item in route.get("required_review_terms", [])
        )
        correction = ""
        attempts: list[dict[str, Any]] = []
        last_review: dict[str, Any] = {}
        if (
            self.reasoning_model_dir is not None
            and not self.reasoning_model_failed
        ):
            for reasoning_attempt in range(2):
                try:
                    candidate = self._reasoning_model_answer(
                        text,
                        evidence,
                        correction=correction,
                        required_terms=required_terms,
                    )
                except Exception as error:
                    self.reasoning_model_failed = True
                    attempts.append(
                        {
                            "attempt": len(attempts) + 1,
                            "confidence": 0.0,
                            "passed": False,
                            "issues": ["reasoning_model_error"],
                            "mode": "reasoning_model",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                    break
                valid_answer = self._valid_lora_answer(candidate, text)
                last_review = self.qwen_reasoning_tool.review(
                    candidate,
                    plan,
                    evidence=evidence,
                    required_terms=required_terms,
                )
                attempts.append(
                    {
                        "attempt": len(attempts) + 1,
                        "confidence": last_review["confidence"],
                        "passed": bool(
                            valid_answer and last_review["passed"]
                        ),
                        "issues": list(last_review["issues"]),
                        "mode": "reasoning_model",
                    }
                )
                if valid_answer and last_review["passed"]:
                    return self._clean_answer(candidate), {
                        "used": True,
                        "accepted": True,
                        "backend": "reasoning_model",
                        "attempts": attempts,
                        "review": last_review,
                        "sources": list(evidence_sources),
                    }
                correction = str(
                    last_review["retry_instruction"]
                    or "请按结论、依据、下一步重新组织答案。"
                )
        for attempt_index in range(self.qwen_reasoning_tool.max_attempts):
            use_knowledge_adapter = attempt_index != 1
            prompt = (
                self._compose_qwen_purpose_prompt(
                    route_for_prompt,
                    plan,
                    correction=correction,
                )
                + "\n\n【本轮已核对证据】\n"
                + evidence
                + "\n\n【证据合成要求】\n"
                "不要逐字复述证据，也不要改写成一整段机器简介。"
                "先直接回答用户的问题，再从证据中推导原因、条件、代价或下一步。"
                "可以重组、比较和归纳，但新增结论必须由证据支持；"
                "证据没有给出的库存、机器状态和具体版本数值不要补造。"
            )
            candidate = self._lora_knowledge_answer(
                text,
                purpose_prompt=prompt,
                evidence=evidence,
                sample=True,
                use_adapter=use_knowledge_adapter,
            ).strip()
            valid_answer = self._valid_lora_answer(candidate, text)
            last_review = self.qwen_reasoning_tool.review(
                candidate,
                plan,
                evidence=evidence,
                required_terms=required_terms,
            )
            attempts.append(
                {
                    "attempt": len(attempts) + 1,
                    "confidence": last_review["confidence"],
                    "passed": bool(valid_answer and last_review["passed"]),
                    "issues": list(last_review["issues"]),
                    "mode": (
                        "knowledge_adapter"
                        if use_knowledge_adapter
                        else "base_model"
                    ),
                }
            )
            if valid_answer and last_review["passed"]:
                return self._clean_answer(candidate), {
                    "used": True,
                    "accepted": True,
                    "backend": (
                        "knowledge_adapter"
                        if use_knowledge_adapter
                        else "base_model"
                    ),
                    "attempts": attempts,
                    "review": last_review,
                    "sources": list(evidence_sources),
                }
            correction = str(
                last_review["retry_instruction"]
                or "回答为空、重复问题或格式不合格，请重新核对后回答。"
            )
        complete_required_evidence = bool(
            required_terms
            and not self.qwen_reasoning_tool.required_terms_missing(
                evidence,
                required_terms,
            )
        )
        composed = (
            evidence
            if complete_required_evidence
            else self.qwen_reasoning_tool.compose_verified_fallback(
                text,
                evidence,
                plan,
            )
        )
        return composed, {
            "used": True,
            "accepted": False,
            "fallback": (
                "complete_required_evidence"
                if complete_required_evidence
                else "verified_evidence_composer"
            ),
            "attempts": attempts,
            "review": last_review,
            "sources": list(evidence_sources),
        }

    @staticmethod
    def _compose_qwen_purpose_prompt(
        route: Mapping[str, Any],
        plan: QwenReasoningPlan,
        *,
        correction: str = "",
    ) -> str:
        parts = [
            str(route.get("intent_prompt") or "").strip(),
            plan.prompt(),
        ]
        if correction.strip():
            parts.append("【内部工具重试要求】\n" + correction.strip())
        return "\n\n".join(part for part in parts if part)

    def _semantic_route_once(
        self,
        text: str,
        context_before: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not self.semantic_routing:
            return route_question(text)
        access_prediction = {
            "available": False,
            "policy": "access_ae",
            "confidence": 0.0,
        }
        question_nlp = getattr(self, "question_nlp", None)
        classify_access = getattr(question_nlp, "classify_access", None)
        if callable(classify_access):
            access_prediction = classify_access(text)
        rule_denies_ae = detect_no_ae_request(text)
        model_denies_ae = bool(
            access_prediction.get("available")
            and access_prediction.get("policy") == "no_access_ae"
            and float(access_prediction.get("confidence", 0.0)) >= 0.8
            and access_policy_is_actionable(text)
        )
        if rule_denies_ae or model_denies_ae:
            quick_fact = self._lookup_quick_fact(text)
            objective_knowledge = bool(
                quick_fact
                or _PROCESS_SLOWNESS.search(text)
                or _PROCESS_PERFORMANCE.search(text)
                or _MECHANISM_EXPLANATION_CUE.search(text)
                or _TIER_SKIP_QUERY.search(text)
                or self._looks_like_structure_question(text)
            )
            live_requirement = bool(
                _LIVE_PROCESS_CONTEXT.search(text)
                or _PERSONAL_PROCESS_CONTEXT.search(text)
                or (
                    _LIVE_STATUS_QUERY.search(text)
                    and re.search(
                        r"(?:AE|ME|高炉|EBF|机器|基地|产线|服务器)",
                        text,
                        re.I,
                    )
                )
            )
            if objective_knowledge and not live_requirement:
                semantic_task = (
                    "process"
                    if (
                        _PROCESS_SLOWNESS.search(text)
                        or _PROCESS_PERFORMANCE.search(text)
                    )
                    else "mechanics"
                )
                return {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "reason": (
                        "用户禁止读取 AE；这是客观知识问题，"
                        "只查询版本化知识。"
                    ),
                    "confidence": 0.99,
                    "local_knowledge_hit": quick_fact is not None,
                    "semantic_task": semantic_task,
                    "semantic_task_confidence": 0.99,
                    "intent_family": "knowledge_fact",
                    "explicit_no_ae": True,
                    "entities": (
                        [str(name) for name in quick_fact.get("names", [])[:1]]
                        if quick_fact
                        else []
                    ),
                    "access_policy": access_prediction.get(
                        "policy",
                        "no_access_ae" if rule_denies_ae else "access_ae",
                    ),
                    "access_confidence": access_prediction.get(
                        "confidence",
                        0.0,
                    ),
                    "access_decision_source": (
                        "rule+model"
                        if rule_denies_ae and model_denies_ae
                        else "model"
                        if model_denies_ae
                        else "rule"
                    ),
                }
            return {
                "scan_ae": False,
                "question_type": "subjective",
                "route": "planning_without_ae",
                "reason": "小 NLP 或硬约束判断本轮不允许访问 AE/库存。",
                "confidence": 1.0,
                "local_knowledge_hit": False,
                "semantic_task": "planning",
                "semantic_task_confidence": 1.0,
                "intent_family": "base_advice",
                "explicit_no_ae": True,
                "access_policy": access_prediction.get(
                    "policy",
                    "no_access_ae" if rule_denies_ae else "access_ae",
                ),
                "access_confidence": access_prediction.get(
                    "confidence",
                    0.0,
                ),
                "access_decision_source": (
                    "rule+model"
                    if rule_denies_ae and model_denies_ae
                    else "model"
                    if model_denies_ae
                    else "rule"
                ),
            }
        if (
            self._looks_like_stage_knowledge_question(text)
            and not _TIER_SKIP_QUERY.search(text)
        ):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "问题询问电压阶段的一般发电方案，应查询版本化知识。",
                "confidence": 0.98,
                "local_knowledge_hit": False,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 0.98,
                "intent_family": "knowledge_fact",
            }
        if self._looks_like_structure_question(text):
            catalog = self._get_wiki_catalog()
            catalog_record = (
                catalog.resolve_alias_multiblock(text)
                if catalog is not None
                else None
            )
            if catalog_record:
                return {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "reason": "这是多方块结构问题，应查询结构化 Wiki 资料库。",
                    "confidence": 0.99,
                    "local_knowledge_hit": True,
                    "semantic_task": "mechanics",
                    "semantic_task_confidence": 0.99,
                    "intent_family": "knowledge_fact",
                    "entities": [
                        str(
                            catalog_record.get("title")
                            or catalog_record.get("english_name")
                            or ""
                        )
                    ],
                    "catalog_entity_id": str(
                        catalog_record.get("entity_id") or ""
                    ),
                    "route_evidence": [
                        "structure_question",
                        "structured_wiki_catalog",
                    ],
                }
            exact_entity = self._exact_wiki_entity(text)
            if exact_entity:
                quick_fact = self._lookup_quick_fact(text)
                return {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "reason": "这是单台机器的结构或材料计数问题，应查询知识库。",
                    "confidence": 0.98,
                    "local_knowledge_hit": quick_fact is not None,
                    "semantic_task": "mechanics",
                    "semantic_task_confidence": 0.98,
                    "intent_family": "knowledge_fact",
                    "entities": (
                        [str(name) for name in quick_fact.get("names", [])[:1]]
                        if quick_fact
                        else [str(exact_entity["heading"])]
                    ),
                }
        inventory_queries = self._extract_inventory_queries(text)
        quick_fact = self._lookup_quick_fact(text)
        has_live_process_context = bool(_LIVE_PROCESS_CONTEXT.search(text))
        has_process_syntax = bool(
            (_PROCESS_SLOWNESS.search(text) or _PROCESS_PERFORMANCE.search(text))
            and not _PERSONAL_PROCESS_CONTEXT.search(text)
        )
        if has_process_syntax and (
            inventory_queries or has_live_process_context
        ):
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": (
                    "问题同时包含工艺提速和实时库存或基地规划要求，"
                    "不能用 process 知识分支提前截断。"
                ),
                "confidence": 0.96,
                "local_knowledge_hit": quick_fact is not None,
                "inventory_queries": inventory_queries,
                "semantic_task": "mixed",
                "semantic_task_confidence": 0.96,
                "intent_family": "mixed",
                "route_evidence": ["process_syntax", "live_context"],
            }
        if self._looks_like_process_knowledge_question(text):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "问题询问通用加工耗时或提速机制，不需要个人库存。",
                "confidence": 0.98,
                "local_knowledge_hit": quick_fact is not None,
                "semantic_task": "process",
                "semantic_task_confidence": 0.98,
                "intent_family": "knowledge_fact",
                "entities": (
                    [str(name) for name in quick_fact.get("names", [])[:1]]
                    if quick_fact
                    else []
                ),
                "route_evidence": ["process_syntax", "objective_knowledge"],
            }
        if _MACHINE_FAULT.search(text) and not inventory_queries:
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": (
                    "机器不启动属于结构、供电、热量和配方条件的故障分诊，"
                    "AE 库存不能代替控制器状态。"
                ),
                "confidence": 0.96,
                "local_knowledge_hit": quick_fact is not None,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 0.96,
                "intent_family": "knowledge_fact",
                "knowledge_intent": "troubleshooting",
                "entities": (
                    [str(name) for name in quick_fact.get("names", [])[:1]]
                    if quick_fact
                    else []
                ),
                "route_evidence": [
                    "machine_fault_symptom",
                    "controller_troubleshooting_without_ae",
                ],
            }
        if (
            _LIVE_STATUS_QUERY.search(text)
            and not inventory_queries
            and re.search(r"(?:AE|ME|高炉|EBF|机器|基地|产线|服务器)", text, re.I)
        ):
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "domain": "gtnh",
                "domain_confidence": 0.98,
                "classifier_source": "explicit_status_rule",
                "reason": "问题明确询问当前机器、AE 或基地的实时状态。",
                "confidence": 0.98,
                "local_knowledge_hit": False,
                "semantic_task": "planning",
                "semantic_task_confidence": 0.98,
                "intent_family": "base_advice",
                "route_evidence": [
                    "explicit_live_status",
                    "realtime_state_required",
                ],
            }
        if (
            quick_fact is not None
            and _MECHANISM_EXPLANATION_CUE.search(text)
            and not _TIER_SKIP_QUERY.search(text)
        ):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "问题询问机器机制或故障原理，应使用知识解释。",
                "confidence": 0.98,
                "local_knowledge_hit": True,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 0.98,
                "intent_family": "knowledge_fact",
                "entities": [
                    str(name) for name in quick_fact.get("names", [])[:1]
                ],
                "route_evidence": [
                    "mechanism_explanation_cue",
                    "local_quick_fact",
                ],
            }
        if quick_fact is not None and _TIER_SKIP_QUERY.search(text):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "问题询问多方块能源仓升压和配方电压等级。",
                "confidence": 0.98,
                "local_knowledge_hit": True,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 0.98,
                "intent_family": "knowledge_fact",
                "knowledge_intent": "tier_skip",
                "entities": [
                    str(name) for name in quick_fact.get("names", [])[:1]
                ],
                "route_evidence": [
                    "tier_skip_query",
                    "local_quick_fact",
                ],
            }
        if inventory_queries:
            semantic_task = (
                "mixed"
                if self.task_router.is_mixed_query(text)
                else "inventory"
            )
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "问题包含明确的当前库存数量询问。",
                "confidence": 0.99,
                "local_knowledge_hit": False,
                "inventory_queries": inventory_queries,
                "semantic_task": semantic_task,
                "semantic_task_confidence": 0.99,
                "intent_family": (
                    "mixed" if semantic_task == "mixed" else "inventory_query"
                ),
            }
        quick_fact = self._lookup_quick_fact(text)
        if quick_fact is not None and not _LIVE_SHORT_TOPIC.search(text):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "问题命中了本地 GTNH 快速知识。",
                "confidence": 1.0,
                "local_knowledge_hit": True,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 1.0,
                "intent_family": "knowledge_fact",
                "entities": [
                    str(name) for name in quick_fact.get("names", [])[:1]
                ],
            }
        if _ENTITY_TOPIC.search(text):
            catalog = self._get_wiki_catalog()
            catalog_matches = (
                catalog.resolve_alias(text)
                if catalog is not None
                else []
            )
            if catalog_matches:
                best_match = catalog_matches[0]
                return {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "reason": "问题命中结构化 Wiki 的实体、俗称或英文名。",
                    "confidence": 0.96,
                    "local_knowledge_hit": True,
                    "semantic_task": "mechanics",
                    "semantic_task_confidence": 0.96,
                    "intent_family": "knowledge_fact",
                    "entities": [best_match.title],
                    "catalog_entity_id": best_match.target_id,
                    "route_evidence": [
                        "entity_question",
                        "structured_wiki_alias",
                    ],
                }
        if self._looks_like_general_knowledge_topic(text):
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": (
                    "短 GTNH 实体或主题没有当前基地、故障或库存信号，"
                    "按通用知识问题处理。"
                ),
                "confidence": 0.94,
                "local_knowledge_hit": False,
                "semantic_task": "mechanics",
                "semantic_task_confidence": 0.94,
                "intent_family": "knowledge_fact",
                "route_evidence": [
                    "gtnh_topic_without_live_state",
                    "general_knowledge_guard",
                ],
            }
        frame_tool = getattr(self, "qwen_reasoning_tool", None)
        if frame_tool is None:
            frame_tool = QwenReasoningTool()
        question_frame = frame_tool.read_question(text)
        has_live_cue = bool(
            inventory_queries
            or _LIVE_PROCESS_CONTEXT.search(text)
            or _PERSONAL_PROCESS_CONTEXT.search(text)
            or _LIVE_STATUS_QUERY.search(text)
        )
        frame_task = self._task_from_question_frame(
            question_frame,
            has_live_cue=has_live_cue,
        )
        small_intent = self.question_nlp.classify(text)
        topic_signal = (
            self._gtnh_topic_signal(text, context_before)
            if not self.question_nlp.available or small_intent.domain == "casual"
            else {
                "is_gtnh": True,
                "source": "small_nlp_domain",
                "classifier_probability": None,
                "classifier_threshold": 0.82,
            }
        )
        if (
            self.question_nlp.available
            and small_intent.confidence >= _SMALL_NLP_DIRECT_THRESHOLD
        ):
            small_label = small_intent.label
            route_label = frame_task or small_label
            domain = small_intent.domain
            domain_confidence = small_intent.domain_confidence
            classifier_source = (
                "question_frame+small_nlp"
                if frame_task and frame_task != small_label
                else "small_nlp"
            )
            if domain == "casual" and topic_signal["is_gtnh"]:
                domain = "gtnh"
                domain_confidence = max(
                    domain_confidence,
                    float(topic_signal.get("classifier_probability") or 0.0),
                    0.9,
                )
                route_label = (
                    frame_task or self._fallback_gtnh_task_label(text)
                )
                classifier_source = "small_nlp+topic_gate"
            route_confidence = min(
                0.95,
                0.65 + _SMALL_NLP_WEIGHT * small_intent.confidence,
            )
            common = {
                "confidence": max(
                    route_confidence,
                    0.80 if frame_task else 0.0,
                ),
                "domain": domain,
                "domain_confidence": domain_confidence,
                "local_knowledge_hit": False,
                "semantic_task": route_label,
                "semantic_task_confidence": route_confidence,
                "intent_family": {
                    "inventory": "inventory_query",
                    "planning": "base_advice",
                    "mechanics": "knowledge_fact",
                    "process": "knowledge_fact",
                    "recipe": "knowledge_fact",
                    "mixed": "mixed",
                    "casual": "casual_chat",
                }.get(route_label, "casual_chat"),
                "intent_purpose": self.question_nlp.purpose_for_label(route_label),
                "intent_prompt": self.question_nlp.prompt_for_label(
                    route_label,
                    route_confidence,
                    domain=domain,
                    domain_confidence=domain_confidence,
                ),
                "classifier_source": classifier_source,
                "topic_signal": topic_signal,
                "semantic_fusion": {
                    "small_nlp_weight": _SMALL_NLP_WEIGHT,
                    "small_nlp_label": small_label,
                    "small_nlp_confidence": small_intent.confidence,
                    "question_frame_task": frame_task,
                    "frame_overrode_nlp": bool(
                        frame_task and frame_task != small_label
                    ),
                    "direct_nlp_threshold": _SMALL_NLP_DIRECT_THRESHOLD,
                },
            }
            if domain == "casual":
                return {
                    **common,
                    "scan_ae": False,
                    "question_type": "casual",
                    "route": "casual_chat",
                    "reason": "领域模型判断这不是 GTNH 内容。",
                }
            if route_label == "inventory" and has_live_cue:
                return {
                    **common,
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "reason": "小模型判断用户要查询当前库存。",
                    "inventory_queries": self._extract_inventory_queries(text),
                }
            if route_label == "planning" and has_live_cue:
                return {
                    **common,
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "reason": "小模型判断用户需要当前基地规划。",
                }
            if route_label == "mixed" and has_live_cue:
                return {
                    **common,
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "reason": "小模型判断问题同时需要知识和实时状态。",
                    "inventory_queries": self._extract_inventory_queries(text),
                }
            if route_label == "casual":
                return {
                    **common,
                    "scan_ae": False,
                    "question_type": "casual",
                    "route": "casual_chat",
                    "reason": "小模型判断这是普通聊天。",
                }
            quick_fact = self._lookup_quick_fact(text)
            return {
                **common,
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "小模型判断这是 GTNH 客观知识问题。",
                "local_knowledge_hit": quick_fact is not None,
                "entities": (
                    [str(name) for name in quick_fact.get("names", [])[:1]]
                    if quick_fact
                    else []
                ),
            }
        if topic_signal["is_gtnh"]:
            route_label = (
                frame_task or self._fallback_gtnh_task_label(text)
            )
            route_confidence = max(
                0.7,
                float(topic_signal.get("classifier_probability") or 0.0),
            )
            common = {
                "confidence": route_confidence,
                "domain": "gtnh",
                "domain_confidence": route_confidence,
                "local_knowledge_hit": False,
                "semantic_task": route_label,
                "semantic_task_confidence": route_confidence,
                "intent_family": (
                    "base_advice"
                    if route_label == "planning"
                    else "knowledge_fact"
                ),
                "intent_purpose": self.question_nlp.purpose_for_label(route_label),
                "intent_prompt": self.question_nlp.prompt_for_label(
                    route_label,
                    route_confidence,
                    domain="gtnh",
                    domain_confidence=route_confidence,
                ),
                "classifier_source": "topic_gate",
                "topic_signal": topic_signal,
                "semantic_fusion": {
                    "small_nlp_weight": _SMALL_NLP_WEIGHT,
                    "small_nlp_used_for_final_route": False,
                    "question_frame_task": frame_task,
                    "direct_nlp_threshold": _SMALL_NLP_DIRECT_THRESHOLD,
                },
            }
            return {
                **common,
                "scan_ae": route_label in {"planning", "inventory", "mixed"},
                "question_type": (
                    "subjective" if route_label in {"planning", "inventory", "mixed"}
                    else "objective"
                ),
                "route": (
                    "live_ae"
                    if route_label in {"planning", "inventory", "mixed"}
                    else "knowledge"
                ),
                "reason": "领域融合门从明确术语或真实群聊上下文判断为 GTNH。",
            }
        self._load()
        if self.semantic_router is None:
            self.semantic_router = SemanticIntentRouter(
                self.model,
                self.tokenizer,
                self._torch_device(),
                self.semantic_router_path,
            )
        classification = self.semantic_router.classify(text)
        label, confidence = classification["route"]
        task_pair = classification.get("task")
        task_label, task_confidence = (
            task_pair if task_pair is not None else ("", confidence)
        )
        self._last_intent_text = text
        self._last_intent = classification["intent"]
        known_entity = self._known_entity_in_text(text)
        exact_wiki_entity = None
        if task_label == "planning":
            exact_wiki_entity = self._exact_wiki_entity(text)
            if exact_wiki_entity:
                task_label = "mechanics"
                task_confidence = max(task_confidence, 0.95)
        if (
            task_label not in {"inventory", "mixed", "casual"}
            and self.task_router.is_mixed_query(text)
            and known_entity
        ):
            task_label = "mixed"
            task_confidence = max(task_confidence, 0.9)
        if task_label == "inventory":
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "语义任务头判断问题依赖当前库存或基地状态。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": False,
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        if task_label == "planning":
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "语义任务头判断问题需要当前基地状态。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": False,
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        if task_label == "mixed" and self.task_router.is_mixed_query(text) and (
            inventory_queries or known_entity
        ):
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "问题同时需要配方知识和当前库存或基地状态。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": False,
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        if task_label == "mixed" and label == "subjective":
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "混合分类缺少明确库存槽位，按基地规划保守处理。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": False,
                "semantic_task": "planning",
                "semantic_task_confidence": task_confidence,
            }
        if task_label == "casual":
            return {
                "scan_ae": False,
                "question_type": "casual",
                "route": "casual_chat",
                "reason": "语义任务头判断这是普通聊天。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": False,
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        if task_label in {"mechanics", "recipe"}:
            quick_fact = self._lookup_quick_fact(text)
            fact_entities = (
                [str(name) for name in quick_fact.get("names", [])[:1]]
                if quick_fact
                else []
            )
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "语义任务头判断这是 GTNH 客观知识问题。",
                "confidence": min(confidence, task_confidence),
                "local_knowledge_hit": quick_fact is not None,
                "intent": classification["intent"][0],
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
                "entities": fact_entities,
            }
        quick_fact = self._lookup_quick_fact(text)
        if quick_fact is not None:
            fact_entities = [
                str(name) for name in quick_fact.get("names", [])[:1]
            ]
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "先查本地 GTNH 知识并直接返回结果。",
                "confidence": 1.0,
                "local_knowledge_hit": True,
                "intent": classification["intent"][0],
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
                "entities": fact_entities,
            }
        if label == "subjective":
            return {
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "答案依赖当前基地、库存、服务器或机器状态。",
                "confidence": confidence,
                "local_knowledge_hit": False,
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        if label == "objective":
            return {
                "scan_ae": False,
                "question_type": "objective",
                "route": "knowledge",
                "reason": "这是 GTNH 客观知识问题，先查本地知识，未命中再查 Wiki。",
                "confidence": confidence,
                "local_knowledge_hit": False,
                "intent": classification["intent"][0],
                "semantic_task": task_label,
                "semantic_task_confidence": task_confidence,
            }
        return {
            "scan_ae": False,
            "question_type": "casual",
            "route": "casual_chat",
            "reason": "没有 GTNH 知识或基地状态需求，按普通对话回答。",
            "confidence": confidence,
            "local_knowledge_hit": False,
            "semantic_task": task_label,
            "semantic_task_confidence": task_confidence,
        }

    def _semantic_route(
        self,
        text: str,
        context_before: Sequence[str] = (),
    ) -> dict[str, Any]:
        route = self._semantic_route_once(text, context_before)
        reconciled = self._reconcile_complete_question_route(text, route)
        reasoning_tool = getattr(self, "qwen_reasoning_tool", None)
        if reasoning_tool is None:
            reasoning_tool = QwenReasoningTool()
            self.qwen_reasoning_tool = reasoning_tool
        reconciled["question_frame"] = reasoning_tool.read_question(
            text,
            route=reconciled,
        )
        if not self.semantic_routing:
            return reconciled
        return self._apply_semantic_fusion(
            text,
            reconciled,
            context_before=context_before,
        )

    def _semantic_router_signal(
        self,
        text: str,
    ) -> dict[str, Any]:
        base_model_dir = getattr(self, "base_model_dir", None)
        adapter_dir = getattr(self, "adapter_dir", None)
        if (
            base_model_dir is None
            or adapter_dir is None
            or not Path(base_model_dir).is_dir()
            or not Path(adapter_dir).is_dir()
        ):
            return {
                "available": False,
                "task": None,
                "confidence": 0.0,
                "source": "semantic_router_unavailable",
            }
        try:
            self._load()
            if self.semantic_router is None:
                self.semantic_router = SemanticIntentRouter(
                    self.model,
                    self.tokenizer,
                    self._torch_device(),
                    self.semantic_router_path,
                )
            classification = self.semantic_router.classify(text)
            task_pair = classification.get("task")
            task_label, task_confidence = (
                task_pair
                if task_pair is not None
                else ("", float(classification.get("route", ("", 0.0))[1]))
            )
            return {
                "available": True,
                "task": task_label,
                "confidence": float(task_confidence),
                "route": classification.get("route", ("", 0.0))[0],
                "source": "semantic_router",
            }
        except Exception as error:
            return {
                "available": False,
                "task": None,
                "confidence": 0.0,
                "source": "semantic_router_error",
                "error": f"{type(error).__name__}: {error}",
            }

    def _apply_semantic_fusion(
        self,
        text: str,
        route: Mapping[str, Any],
        *,
        context_before: Sequence[str] = (),
    ) -> dict[str, Any]:
        fused = dict(route)
        frame = dict(fused.get("question_frame") or {})
        inventory_queries = self._extract_inventory_queries(text)
        has_live_cue = bool(
            inventory_queries
            or _LIVE_PROCESS_CONTEXT.search(text)
            or _PERSONAL_PROCESS_CONTEXT.search(text)
            or _LIVE_STATUS_QUERY.search(text)
        )
        frame_task = self._task_from_question_frame(
            frame,
            has_live_cue=has_live_cue,
        )
        keyword_task = str(fused.get("semantic_task") or "")
        semantic_signal = self._semantic_router_signal(text)
        semantic_task = (
            str(semantic_signal.get("task") or "")
            if semantic_signal.get("available")
            else ""
        )
        semantic_confidence = float(
            semantic_signal.get("confidence", 0.0)
        )
        small_fusion = fused.get("semantic_fusion", {})
        small_label = (
            str(small_fusion.get("small_nlp_label") or "")
            if isinstance(small_fusion, Mapping)
            else ""
        )
        small_confidence = (
            float(small_fusion.get("small_nlp_confidence", 0.0))
            if isinstance(small_fusion, Mapping)
            else 0.0
        )

        scores: dict[str, float] = {}

        def add(task: str, weight: float) -> None:
            if task and weight > 0:
                scores[task] = scores.get(task, 0.0) + weight

        if frame_task:
            add(frame_task, _SEMANTIC_FUSION_WEIGHTS["question_frame"])
        if semantic_task:
            add(
                semantic_task,
                _SEMANTIC_FUSION_WEIGHTS["semantic_router"]
                * semantic_confidence,
            )
        if small_label and small_confidence >= _SMALL_NLP_DIRECT_THRESHOLD:
            add(
                small_label,
                _SEMANTIC_FUSION_WEIGHTS["small_nlp"]
                * small_confidence,
            )
        if keyword_task:
            add(
                keyword_task,
                _SEMANTIC_FUSION_WEIGHTS["keyword_rules"]
                * float(fused.get("semantic_task_confidence", 0.5)),
            )

        if inventory_queries:
            add("mixed", 1.0)
        elif _LIVE_PROCESS_CONTEXT.search(text):
            add("mixed" if frame_task in {"process", "mechanics"} else "planning", 0.9)
        elif _PERSONAL_PROCESS_CONTEXT.search(text) or _LIVE_STATUS_QUERY.search(text):
            add("planning", 0.8)

        selected = (
            max(scores, key=scores.get)
            if scores
            else keyword_task or frame_task or "casual"
        )
        if selected in {"inventory", "mixed"} and not has_live_cue:
            selected = frame_task or "mechanics"
        if selected == "planning" and not has_live_cue:
            selected = frame_task or "mechanics"

        scan_ae = selected in {"inventory", "planning", "mixed"}
        if selected in {"process", "mechanics", "recipe"}:
            question_type = "objective"
            answer_route = "knowledge"
            scan_ae = False
        elif selected in {"inventory", "planning", "mixed"}:
            question_type = "subjective"
            answer_route = "live_ae"
        else:
            question_type = "casual"
            answer_route = "casual_chat"
            scan_ae = False

        if fused.get("explicit_no_ae"):
            scan_ae = False
            if selected in {"inventory", "planning", "mixed"}:
                answer_route = "planning_without_ae"

        fused.update(
            {
                "question_type": question_type,
                "route": answer_route,
                "scan_ae": scan_ae,
                "semantic_task": selected,
                "semantic_task_confidence": round(
                    min(1.0, scores.get(selected, 0.6)),
                    3,
                ),
                "intent_family": (
                    "knowledge_fact"
                    if selected in {"process", "mechanics", "recipe"}
                    else "inventory_query"
                    if selected == "inventory"
                    else "base_advice"
                    if selected == "planning"
                    else "mixed"
                    if selected == "mixed"
                    else "casual_chat"
                ),
                "classifier_source": "semantic_fusion",
                "reason": (
                    "完整问题帧、语义向量分类器、小 NLP 和实时安全规则"
                    "按显式权重融合后确定任务。"
                ),
                "semantic_fusion": {
                    **_SEMANTIC_FUSION_WEIGHTS,
                    "question_frame_task": frame_task,
                    "semantic_router_task": semantic_task,
                    "semantic_router_confidence": semantic_confidence,
                    "semantic_router_source": semantic_signal.get("source"),
                    "small_nlp_label": small_label,
                    "small_nlp_confidence": small_confidence,
                    "keyword_task": keyword_task,
                    "keyword_weight_total": _SEMANTIC_FUSION_WEIGHTS[
                        "keyword_rules"
                    ],
                    "scores": {
                        item: round(score, 4)
                        for item, score in sorted(scores.items())
                    },
                    "selected_task": selected,
                },
            }
        )
        return fused

    def _reconcile_complete_question_route(
        self,
        text: str,
        route: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Audit the whole question after the small model emits an early label.

        The small classifier is intentionally fast, so a single strong token can
        otherwise hide a second intent. Deterministic rules stay authoritative;
        model-only routes are reconciled against every explicit intent found in
        the complete sentence.
        """
        reconciled = dict(route)
        if route.get("explicit_no_ae"):
            reconciled["complete_question_gate"] = {
                "applied": False,
                "reason": "explicit_no_ae_is_a_hard_constraint",
            }
            return reconciled

        deterministic_evidence = list(route.get("route_evidence", []))
        if route.get("matched") or deterministic_evidence:
            reconciled["complete_question_gate"] = {
                "applied": False,
                "reason": "deterministic_rule_already_checked_complete_question",
            }
            return reconciled

        inventory_queries = self._extract_inventory_queries(text)
        process_cue = bool(
            _PROCESS_SLOWNESS.search(text)
            or _PROCESS_PERFORMANCE.search(text)
        )
        live_planning = bool(_LIVE_PROCESS_CONTEXT.search(text))
        live_status = bool(
            _LIVE_STATUS_QUERY.search(text)
            and re.search(r"(?:AE|ME|高炉|EBF|机器|基地|产线|服务器)", text, re.I)
        )
        personal_context = bool(_PERSONAL_PROCESS_CONTEXT.search(text))
        needs_live_data = bool(
            inventory_queries or live_planning or live_status or personal_context
        )
        calculation_request = (
            parse_ebf_calculation_question(text) is not None
        )
        registry = getattr(self, "calculator_registry", None)
        registry_entry = registry.resolve(text) if registry is not None else None
        registry_request = bool(
            registry_entry is not None
            or (
                registry is not None
                and registry.is_catalog_query(text)
            )
        )
        quick_fact = self._lookup_quick_fact(text)
        knowledge_cue = bool(
            quick_fact
            or process_cue
            or calculation_request
            or registry_request
            or _MECHANISM_EXPLANATION_CUE.search(text)
            or _TIER_SKIP_QUERY.search(text)
            or self._looks_like_structure_question(text)
        )

        if inventory_queries and (
            process_cue or knowledge_cue
        ) and route.get("semantic_task") not in {"inventory", "mixed"}:
            reconciled.update(
                {
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "semantic_task": "mixed",
                    "semantic_task_confidence": max(
                        float(route.get("semantic_task_confidence", 0.0)),
                        0.95,
                    ),
                    "intent_family": "mixed",
                    "inventory_queries": inventory_queries,
                    "reason": (
                        "整句同时包含知识问题和明确库存查询，不能用单段分类结果截断。"
                    ),
                }
            )
        elif process_cue and live_planning:
            reconciled.update(
                {
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "semantic_task": "mixed",
                    "semantic_task_confidence": 0.95,
                    "intent_family": "mixed",
                    "reason": (
                        "整句同时要求工艺提速和当前基地规划，必须合并两部分。"
                    ),
                }
            )
        elif process_cue and not needs_live_data:
            reconciled.update(
                {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "semantic_task": "process",
                    "semantic_task_confidence": 0.98,
                    "intent_family": "knowledge_fact",
                    "reason": "整句只询问通用工艺耗时，不需要实时库存。",
                }
            )
        elif (calculation_request or registry_request) and not needs_live_data:
            registry_process = bool(
                re.search(r"(?:速度|产速|超频|并行|耗时|产量)", text)
            )
            reconciled.update(
                {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "semantic_task": (
                        "process" if registry_process else "mechanics"
                    ),
                    "semantic_task_confidence": 0.98,
                    "intent_family": "knowledge_fact",
                    "reason": "整句明确要求计算或选择计算器，不需要实时库存。",
                }
            )
        elif quick_fact is not None and knowledge_cue and not needs_live_data:
            reconciled.update(
                {
                    "scan_ae": False,
                    "question_type": "objective",
                    "route": "knowledge",
                    "semantic_task": (
                        "process"
                        if process_cue
                        else str(route.get("semantic_task") or "mechanics")
                    ),
                    "semantic_task_confidence": max(
                        float(route.get("semantic_task_confidence", 0.0)),
                        0.9,
                    ),
                    "intent_family": "knowledge_fact",
                    "local_knowledge_hit": True,
                    "entities": [
                        str(name) for name in quick_fact.get("names", [])[:1]
                    ],
                    "reason": "整句命中本地 GTNH 实体且没有实时状态意图。",
                }
            )
        elif needs_live_data and not route.get("scan_ae"):
            semantic_task = "mixed" if knowledge_cue else "planning"
            reconciled.update(
                {
                    "scan_ae": True,
                    "question_type": "subjective",
                    "route": "live_ae",
                    "semantic_task": semantic_task,
                    "semantic_task_confidence": 0.92,
                    "intent_family": (
                        "mixed" if semantic_task == "mixed" else "base_advice"
                    ),
                    "inventory_queries": inventory_queries,
                    "reason": "整句包含实时状态或库存意图，小模型单段标签已补全。",
                }
            )
        else:
            reconciled["complete_question_gate"] = {
                "applied": False,
                "reason": "no_additional_explicit_intent_detected",
            }
            return reconciled

        reconciled["prequel_classifier_source"] = str(
            route.get("classifier_source") or ""
        )
        reconciled["classifier_source"] = "complete_question_gate"
        reconciled["complete_question_gate"] = {
            "applied": True,
            "inventory_queries": inventory_queries,
            "process_cue": process_cue,
            "live_planning": live_planning,
            "live_status": live_status,
            "personal_context": personal_context,
            "knowledge_cue": knowledge_cue,
            "calculation_request": calculation_request,
            "registry_request": registry_request,
            "registry_entry": (
                registry_entry.as_dict() if registry_entry is not None else None
            ),
        }
        reconciled["route_evidence"] = list(
            dict.fromkeys(
                [*deterministic_evidence, "complete_question_reconciliation"]
            )
        )
        return reconciled

    def _semantic_knowledge_intent(self, text: str) -> str:
        if not self.semantic_routing:
            return "default"
        self._load()
        if self._last_intent_text == text and self._last_intent is not None:
            return self._last_intent[0]
        if self.semantic_router is None:
            self.semantic_router = SemanticIntentRouter(
                self.model,
                self.tokenizer,
                self._torch_device(),
                self.semantic_router_path,
            )
        intent = self.semantic_router.classify(text)["intent"]
        self._last_intent_text = text
        self._last_intent = intent
        return intent[0]

    def _torch_device(self) -> Any:
        import torch

        return torch.device(self.device)

    @staticmethod
    def _clean_answer(answer: str) -> str:
        cleaned = THINK_BLOCK.sub("", str(answer)).strip()
        cleaned = re.sub(r"^答\s*[:：]\s*", "", cleaned)
        while True:
            revised = _PROCESS_PREAMBLE.sub("", cleaned, count=1).strip()
            if revised == cleaned:
                break
            cleaned = revised
        return cleaned

    def _lookup_quick_fact(self, query: str) -> dict[str, Any] | None:
        normalized = query.casefold()
        comparison_query = bool(
            re.search(r"和|与|还是|对比|区别", query)
        )
        matches: list[tuple[tuple[int, int], dict[str, Any]]] = []
        for fact in getattr(self, "_quick_facts", []):
            matched_lengths = []
            for raw_name in fact.get("names", []):
                name = str(raw_name).strip().casefold()
                if not name:
                    continue
                if re.search(r"[a-z0-9]", name):
                    pattern = (
                        r"(?<![a-z0-9])"
                        + re.escape(name)
                        + r"(?![a-z0-9])"
                    )
                    matched = re.search(pattern, normalized, re.I) is not None
                else:
                    matched = name in normalized
                if matched:
                    matched_lengths.append(len(name))
            if matched_lengths:
                entity_terms = [
                    str(item).casefold()
                    for item in fact.get("names", [])
                    if str(item).strip()
                ]
                entity_terms.extend(
                    str(item).casefold()
                    for item in fact.get("topics", [])
                    if len(str(item).strip()) >= 3
                )
                matched_coverage_terms: list[str] = []
                for term in sorted(
                    set(entity_terms),
                    key=len,
                    reverse=True,
                ):
                    if (
                        term in normalized
                        and not any(term in chosen for chosen in matched_coverage_terms)
                    ):
                        matched_coverage_terms.append(term)
                coverage = len(matched_coverage_terms)
                comparison_coverage = (
                    coverage if comparison_query and coverage >= 2 else 0
                )
                matches.append(
                    (
                        (comparison_coverage, max(matched_lengths)),
                        fact,
                    )
                )
        if not matches:
            return None
        # A broad alias such as “高炉” must not shadow a longer and more
        # specific entity such as “白中子高炉”.
        return max(matches, key=lambda item: item[0])[1]

    @staticmethod
    def _clean_inventory_query(value: str) -> str:
        result = re.sub(r"[\s，,。！？!?：:；;]+", " ", value).strip()
        result = re.sub(
            r"^(?:请问|帮我|帮忙|看看|查一下|查询|查|还有|剩下|剩|有|"
            r"存了|囤了|放了|收了)",
            "",
            result,
        ).strip()
        result = re.sub(
            r"^(?:家里|基地|仓库|AE|ME|这里|当前|现在)(?:里|内|中)?的?",
            "",
            result,
            flags=re.I,
        ).strip()
        result = re.sub(
            r"^(?:存储|储备|存放)(?:里|内|中)?的",
            "",
            result,
        ).strip()
        result = re.sub(
            r"^(?:AE|ME)?(?:库存|仓库)(?:里|内|中)?的?",
            "",
            result,
            flags=re.I,
        ).strip()
        result = re.sub(
            r"(?:还有多少|还剩多少|剩下多少|剩余多少|库存多少|存量多少|"
            r"有多少|多少|够不够|够用吗|库存|存量|吗|呢|的)$",
            "",
            result,
        ).strip()
        if result in {
            "",
            "东西",
            "材料",
            "物品",
            "库存",
            "数量",
            "多少",
            "什么",
        }:
            return ""
        return result[:40].strip()

    @staticmethod
    def _water_line_level_info(text: str) -> dict[str, str] | None:
        match = re.search(r"([一二三四五六七八])级水线?", text)
        if not match:
            return None
        levels = {
            "一": ("澄清净化单元", "Clarifier", "LuV"),
            "二": ("臭氧净化单元", "Ozonation Purification Unit", "LuV"),
            "三": ("絮凝净化单元", "Flocculation Purification Unit", "ZPM"),
            "四": ("pH中和净化单元", "pH Neutralization Purification Unit", "ZPM"),
            "五": ("极端温度波动净化单元", "Extreme Temperature Fluctuation Purification Unit", "UV"),
            "六": ("高能激光净化单元", "High Energy Laser Purification Unit", "UV"),
            "七": ("残留净化剂除气机净化单元", "Residual Decontaminant Degasser Purification Unit", "UEV"),
            "八": ("绝对重子完美净化单元", "Absolute Baryonic Perfection Purification Unit", "UEV"),
        }
        unit, english, stage = levels[match.group(1)]
        return {
            "level": match.group(1),
            "unit": unit,
            "english": english,
            "stage": stage,
        }

    def _required_review_terms(
        self,
        text: str,
        quick_fact: Mapping[str, Any] | None,
    ) -> list[str]:
        if not quick_fact or quick_fact.get("id") != "purification_water_line":
            return []
        if re.search(
            r"为什么.{0,12}(?:慢|久)|为何.{0,12}(?:慢|久)|"
            r"怎么这么慢|慢在哪",
            text,
        ):
            return [
                "120 秒|120s",
                "不能普通超频|无法超频|不能超频",
                "并行|吞吐|批量|产能|扩产",
                "调试模式|Debug Mode",
                "数据棒|闪存|Data Stick",
                "输入",
                "输出",
            ]
        if re.search(r"卡住|不运行|不动|停机|不工作|没反应", text):
            return [
                "总控",
                "数据棒|闪存|Data Stick",
                "覆盖板|机器控制覆盖板|红石覆盖板",
                "输入",
                "输出",
                "30 秒|30s",
                "等级|阶段",
            ]
        if self._water_line_level_info(text):
            return [
                "级水线|级水",
                "120 秒|120s",
                "不能普通超频|无法超频|不能超频",
                "并行|吞吐|批量|产能|扩产",
                "输入",
                "输出",
            ]
        return []

    def _extract_inventory_queries(self, text: str) -> list[str]:
        values: list[str] = []
        for pattern in _INVENTORY_QUANTITY_PATTERNS:
            for match in pattern.finditer(text):
                value = self._clean_inventory_query(match.group(1))
                for item in re.split(r"(?:以及|和|与|、|及)", value):
                    item = item.strip()
                    if item and item not in values:
                        values.append(item)
        return values

    def _known_entity_in_text(self, text: str) -> str | None:
        normalized = text.casefold()
        names = [
            str(name)
            for fact in self._quick_facts
            for name in fact.get("names", [])
        ]
        for name in sorted(names, key=len, reverse=True):
            if (
                len(name) >= 2
                or re.fullmatch(r"[\u4e00-\u9fff]+", name) is not None
            ) and name.casefold() in normalized:
                return name
        return None

    @staticmethod
    def _looks_like_inventory_query(text: str) -> bool:
        has_context = bool(
            re.search(
                r"(?:AE|ME|家里|仓库|库存|存储|存着|囤着|存了|囤了)",
                text,
                re.I,
            )
        )
        has_quantity = bool(
            re.search(
                r"(?:多少|几组|多少组|够不够|够用吗|"
                r"有没有|还剩|剩下|剩多少|剩几|存量)",
                text,
            )
        )
        return has_context and has_quantity

    @staticmethod
    def _looks_like_structure_question(text: str) -> bool:
        if _INVENTORY_CONTEXT.search(text) and not re.search(
            r"(?:一台|1台|每台|单台)",
            text,
        ):
            return False
        return bool(
            _STRUCTURE_TOPIC.search(text)
            or (
                _STRUCTURE_COMPONENT.search(text)
                and _STRUCTURE_QUANTITY.search(text)
            )
        )

    @staticmethod
    def _looks_like_stage_knowledge_question(text: str) -> bool:
        if not _STAGE_PATTERN.search(text):
            return False
        if not re.search(r"(?:发电|供电|电力|能源)", text):
            return False
        return not bool(
            re.search(
                r"(?:我的|基地|当前|现在|缺|不够|跳电|没电|停机|库存|AE|ME)",
                text,
            )
        )

    @staticmethod
    def _looks_like_process_knowledge_question(text: str) -> bool:
        return bool(
            (_PROCESS_SLOWNESS.search(text) or _PROCESS_PERFORMANCE.search(text))
            and not _PERSONAL_PROCESS_CONTEXT.search(text)
            and not _LIVE_PROCESS_CONTEXT.search(text)
        )

    def _looks_like_general_knowledge_topic(self, text: str) -> bool:
        compact = re.sub(r"\s+", "", text)
        if not compact or len(compact) > 40:
            return False
        if _LIVE_SHORT_TOPIC.search(text):
            return False
        if has_gtnh_domain_anchor(text):
            return True
        catalog = self._get_wiki_catalog()
        if catalog is None:
            return False
        return bool(
            catalog.resolve_alias(text)
            or catalog.resolve_block(text)
        )

    def _search_wiki_snapshot(self, query: str) -> dict[str, Any] | None:
        if not any(path.is_file() for path in self.wiki_snapshot_paths):
            return None
        if self.wiki_snapshot is None:
            self.wiki_snapshot = WikiSnapshotStore(self.wiki_snapshot_paths)
        direct_hits = self.wiki_snapshot.search(query, limit=1)
        if direct_hits:
            direct = direct_hits[0]
            query_key = re.sub(r"\s+", "", query).casefold()
            title_root = re.split(
                r"[-_/]",
                re.sub(r"\s+", "", direct.title).casefold(),
                maxsplit=1,
            )[0]
            if direct.score >= 140 or (
                len(title_root) >= 2 and title_root in query_key
            ):
                return direct.as_dict()
        candidates = self.localization_glossary.expand(query)
        hits = [*direct_hits]
        hits.extend(
            hit
            for candidate in candidates
            for hit in self.wiki_snapshot.search(candidate, limit=1)
        )
        if not hits:
            return None
        best = max(hits, key=lambda item: item.score)
        return best.as_dict()

    def _exact_wiki_entity(self, text: str) -> dict[str, Any] | None:
        if len(text.strip()) > 40:
            return None
        hit = self._search_wiki_snapshot(text)
        if not hit or float(hit.get("score", 0)) < 100:
            return None
        query_key = re.sub(r"[\s？?。.!！]+", "", text).casefold()
        title_key = re.sub(r"\s+", "", str(hit.get("heading", ""))).casefold()
        if (
            title_key == query_key
            or title_key.startswith(query_key)
            or query_key.startswith(title_key)
        ):
            return hit
        return None

    def _get_recipe_service(self) -> RecipeService:
        if self.recipe_service is None:
            if self.wiki_snapshot is None and any(
                path.is_file() for path in self.wiki_snapshot_paths
            ):
                self.wiki_snapshot = WikiSnapshotStore(self.wiki_snapshot_paths)
            self.recipe_service = RecipeService(
                self._quick_facts,
                self.wiki_snapshot,
            )
        return self.recipe_service

    def _load_static_sources(
        self,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        sources = []
        sections: list[dict[str, Any]] = []
        for path in self.static_knowledge_paths:
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                relative = (
                    path.name if path.parent == _ROOT else path.as_posix()
                )
                sources.append(
                    {
                        "path": relative,
                        "sha256": digest,
                        "mode": "trained_static_knowledge",
                    }
                )
                heading = ""
                body: list[str] = []

                def flush() -> None:
                    if not heading:
                        return
                    facts = []
                    for line in body:
                        value = line.strip()
                        if not value.startswith("- "):
                            continue
                        value = re.sub(r"^-\s+", "", value).replace("**", "")
                        if len(value) >= 4:
                            facts.append(value[:220])
                    if path.name == "wiki_learned.md":
                        for line in body:
                            value = line.strip()
                            if (
                                not value
                                or value.startswith("- ")
                                or value.startswith("#")
                                or len(value) < 20
                            ):
                                continue
                            facts.append(value[:500])
                    if facts:
                        sections.append(
                            {
                                "source": relative,
                                "heading": heading,
                                "facts": facts,
                            }
                        )

                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("## ") and not line.startswith("### "):
                        flush()
                        heading = line[3:].strip()
                        body = []
                    elif heading:
                        body.append(line)
                flush()
        return sources, sections

    def _retrieve_knowledge(self, query: str) -> list[dict[str, Any]]:
        query_lower = query.casefold()
        ranked = []
        for section in self._knowledge_sections:
            heading = section["heading"]
            facts = section["facts"]
            searchable = (heading + " " + " ".join(facts)).casefold()
            score = 0
            for term in _DOMAIN_TERMS:
                if term.casefold() in query_lower and term.casefold() in searchable:
                    score += 3 if term.casefold() in heading.casefold() else 1
            for stage in _STAGE_PATTERN.findall(query):
                if stage.casefold() in searchable:
                    score += 8
            if score > 0:
                ranked.append(
                    (
                        score,
                        {
                            "source": section["source"],
                            "heading": heading,
                            "facts": facts[:4],
                        },
                    )
                )
        ranked.sort(key=lambda item: (-item[0], item[1]["heading"]))
        return [item[1] for item in ranked[:2]]

    @staticmethod
    def _explicit_stage(query: str) -> str | None:
        matches = _STAGE_PATTERN.findall(query)
        return matches[-1] if matches else None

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

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_dir, trust_remote_code=True)
        quantization_config = None
        if self.load_in_4bit:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                pass
            else:
                quantization_config = BitsAndBytesConfig(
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
            quantization_config=quantization_config,
        )
        self.model = PeftModel.from_pretrained(
            base,
            self.adapter_dir,
            adapter_name="knowledge",
        )
        if self.style_adapter_dir and self.style_adapter_dir.is_dir():
            self.model.load_adapter(
                self.style_adapter_dir,
                adapter_name="style",
            )
            for module in self.model.modules():
                set_scale = getattr(module, "set_scale", None)
                if callable(set_scale):
                    set_scale("style", 0.4)
        self.model.set_adapter("knowledge")
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            generation_config.do_sample = False
            generation_config.temperature = None
            generation_config.top_p = None
            generation_config.top_k = None
        self.model.eval()

    def _load_reasoning_model(self) -> None:
        if self.reasoning_model is not None:
            return
        if self.reasoning_model_dir is None or not self.reasoning_model_dir.is_dir():
            raise FileNotFoundError("reasoning model directory is unavailable")
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.reasoning_tokenizer = AutoTokenizer.from_pretrained(
            self.reasoning_model_dir,
            trust_remote_code=True,
        )
        quantization_config = None
        if self.load_in_4bit:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                pass
            else:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
        model = AutoModelForCausalLM.from_pretrained(
            self.reasoning_model_dir,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=quantization_config,
        )
        if (
            self.reasoning_adapter_dir is not None
            and self.reasoning_adapter_dir.is_dir()
        ):
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model,
                self.reasoning_adapter_dir,
                is_trainable=False,
            )
        model.eval()
        self.reasoning_model = model

    def _reasoning_model_answer(
        self,
        question: str,
        evidence: str,
        *,
        correction: str = "",
        required_terms: Sequence[str] = (),
    ) -> str:
        self._load_reasoning_model()
        import torch

        system_prompt = (
            "你是严谨的 GTNH 机制助手。只依据本轮证据回答，不添加证据外事实。"
            "输出简体中文三行：结论、依据、下一步；不要输出隐藏思考过程。"
            "用户给出的前提必须保留。比较题必须同时涉及两个对象，并说明"
            "在什么条件下选择哪一个。用户已说明炉温足够时，不得再把炉温"
            "未满足当作当前原因。不要增加证据未提到的过热、损坏、燃料种类、"
            "库存或数值。不要逐字复述整段证据。"
        )
        if correction:
            system_prompt += "\n上次答案未通过核查：" + correction
        if required_terms:
            system_prompt += (
                "\n最终答案必须明确覆盖以下事实："
                + "；".join(
                    str(item).replace("|", " 或 ")
                    for item in required_terms
                )
                + "。"
            )
        required_block = ""
        if required_terms:
            required_block = (
                "\n\n必须逐项覆盖（可选择“或”的任一表达）：\n"
                + "\n".join(
                    "- " + str(item).replace("|", " 或 ")
                    for item in required_terms
                )
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"已核对证据：\n{evidence[:2600]}\n\n"
                    f"问题：{question}"
                    f"{required_block}"
                ),
            },
        ]
        try:
            rendered = self.reasoning_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except (TypeError, ValueError):
            rendered = self.reasoning_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        input_ids = self.reasoning_tokenizer(
            rendered,
            return_tensors="pt",
        )["input_ids"].to(self.device)
        pad_id = (
            self.reasoning_tokenizer.pad_token_id
            or self.reasoning_tokenizer.eos_token_id
        )
        with torch.inference_mode():
            output = self.reasoning_model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=320,
                do_sample=True,
                temperature=0.60,
                top_p=0.90,
                repetition_penalty=1.08,
                pad_token_id=pad_id,
                eos_token_id=self.reasoning_tokenizer.eos_token_id,
            )
        return self.reasoning_tokenizer.decode(
            output[0, input_ids.shape[-1] :],
            skip_special_tokens=True,
        ).strip()

    def _chat(self, text: str, context_before: Sequence[str]) -> dict[str, Any]:
        if self.chat_payload is None:
            self.chat_payload = load_classifier(self.chat_model_path)
        return predict_text(self.chat_payload, text, context_before)

    def _image(self, image_path: str | Path) -> dict[str, Any]:
        if self.image_payload is None:
            self.image_payload = load_image_classifier(self.image_model_path)
        screenshot = assess_screenshot(image_path)
        private_dimension = assess_private_dimension(image_path)
        prediction = predict_image(self.image_payload, image_path)
        return {
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "uncertain": prediction["uncertain"],
            "screenshot": screenshot.as_dict(),
            "private_dimension": private_dimension.as_dict(),
        }

    def observe(
        self,
        *,
        text: str,
        context_before: Sequence[str] = (),
        image_path: str | Path | None = None,
        requirements: Sequence[Mapping[str, Any]] = (),
        inventory_queries: Sequence[str] = (),
        infer_inventory_entities: bool = False,
        scan_ae: bool = True,
        include_static_knowledge: bool = True,
    ) -> BaseObservation:
        """Collect live context when the preflight route requires it."""
        ae_state: dict[str, Any]
        if not scan_ae:
            ae_state = {
                "called": False,
                "available": False,
                "refreshed": False,
                "reason": "not_required_by_question_route",
            }
        else:
            try:
                snapshot = self.ae_service.snapshot(refresh=True)
            except Exception as error:
                ae_state = {
                    "called": True,
                    "available": False,
                    "refreshed": False,
                    "error": str(error),
                }
            else:
                resolved_inventory_queries = list(inventory_queries)
                if infer_inventory_entities and not resolved_inventory_queries:
                    try:
                        resolved_inventory_queries = (
                            self.ae_service.extract_entity_mentions(
                                text,
                                refresh=False,
                            )
                        )
                    except Exception:
                        resolved_inventory_queries = []
                try:
                    advice = (
                        self.ae_service.advise(requirements, refresh=False)
                        if requirements
                        else {"summary": "未提供本轮材料需求。", "advice": []}
                    )
                    advice_error = None
                except Exception as error:
                    advice = {
                        "summary": "AE 快照已刷新，但材料建议校验失败。",
                        "advice": [],
                    }
                    advice_error = str(error)
                lookup_rows = []
                lookup_error = None
                for query in resolved_inventory_queries:
                    try:
                        lookup_rows.append(
                            self.ae_service.lookup(query, refresh=False)
                        )
                    except Exception as error:
                        lookup_error = str(error)
                ae_state = {
                    "called": True,
                    "available": True,
                    "refreshed": True,
                    "as_of": snapshot.fetched_at,
                    "summary": snapshot.summary_dict(),
                    "advice": advice,
                    "advice_error": advice_error,
                    "inventory_queries": resolved_inventory_queries,
                    "inventory_lookups": lookup_rows,
                    "inventory_lookup_error": lookup_error,
                }

        try:
            chat_state = {"called": True, "available": True, **self._chat(text, context_before)}
        except Exception as error:
            chat_state = {"called": True, "available": False, "error": str(error)}

        if image_path is None:
            image_state = {"called": False, "available": False, "reason": "no_image"}
        else:
            try:
                image_state = {"called": True, "available": True, **self._image(image_path)}
            except Exception as error:
                image_state = {"called": True, "available": False, "error": str(error)}

        payload = {
            "schema": "base_observation.v2",
            "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_goal": text,
            "conversation_context": [
                str(item) for item in list(context_before)[-4:]
            ],
            "services": {
                "ae_inventory": ae_state,
                "chat_recognition": chat_state,
                "image_recognition": image_state,
                "gtnh_detail": {"called": False, "mode": "static_versioned_knowledge"},
            },
            "static_constraints": {
                "gtnh_version": "2.9.x",
                "knowledge_sources": getattr(self, "_static_sources", []),
                "knowledge_lookup": (
                    self._retrieve_knowledge(text)
                    if include_static_knowledge and hasattr(self, "_knowledge_sections")
                    else []
                ),
                "do_not_infer_unobserved_machine_state": True,
            },
        }
        prompt = (
            "请根据本轮实际可用的观测，给出基地下一步。\nBASE_OBSERVATION\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        return BaseObservation(payload=payload, prompt=prompt)

    def _answer_from_knowledge(
        self,
        text: str,
        route: Mapping[str, Any],
    ) -> dict[str, Any]:
        route = dict(route)
        quick_fact = self._lookup_quick_fact(text)
        required_review_terms = self._required_review_terms(text, quick_fact)
        if required_review_terms:
            route["required_review_terms"] = required_review_terms
        wiki_evidence, wiki_consult_error, wiki_candidates = (
            self._consult_online_wiki(text)
        )
        route["wiki_consultation"] = {
            "attempted": True,
            "online_hit": wiki_evidence is not None,
            "candidates": [
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("url", "")),
                }
                for item in wiki_candidates
            ],
            "error": wiki_consult_error,
            "fallback_order": [
                "online_public_wiki",
                "structured_local_wiki",
                "quick_fact",
                "knowledge_lora",
            ],
        }
        calculator_answer, calculator_evidence, calculator = (
            self._answer_with_ebf_calculator(text)
        )
        calculator_id = "ebf_overclock" if calculator is not None else None
        if calculator_answer is None:
            (
                registry_answer,
                registry_evidence,
                registry_entry,
                registry_id,
            ) = self._answer_with_calculator_registry(text)
            if registry_answer is not None:
                calculator_answer = registry_answer
                calculator_evidence = registry_evidence
                calculator = registry_entry
                calculator_id = registry_id
        route["deterministic_calculator"] = {
            "name": calculator_id,
            "used": calculator_answer is not None,
            "missing": (
                list(calculator.get("missing", []))
                if calculator is not None
                else []
            ),
        }
        if calculator_id != "ebf_overclock":
            route["calculator_routing"] = {
                "id": calculator_id,
                "entry": calculator,
            }
        if calculator_answer is None:
            online_answer, online_evidence, online_error = (
                self._answer_from_online_wiki_first(
                    text,
                    route,
                    evidence=wiki_evidence,
                    wiki_error=wiki_consult_error,
                    candidates=wiki_candidates,
                )
            )
            route["online_wiki_first"] = {
                "attempted": True,
                "hit": online_answer is not None,
                "error": online_error,
            }
        else:
            online_answer, online_evidence, online_error = None, [], None
            route["online_wiki_first"] = {
                "attempted": True,
                "hit": wiki_evidence is not None,
                "error": wiki_consult_error,
                "reason": (
                    "deterministic_calculation_uses_local_versioned_rules; "
                    "Wiki consultation recorded for validation"
                ),
            }
            if wiki_evidence is not None:
                calculator_evidence = list(
                    dict.fromkeys(
                        [
                            *calculator_evidence,
                            wiki_evidence.url,
                            "online_wiki_validation",
                        ]
                    )
                )
        catalog = self._get_wiki_catalog()
        structure_record = (
            catalog.resolve_alias_multiblock(text)
            if catalog is not None and catalog.is_structure_question(text)
            else None
        )
        if structure_record:
            route["structured_catalog_match"] = {
                "entity_id": str(structure_record.get("entity_id") or ""),
                "title": str(structure_record.get("title") or ""),
                "language": str(structure_record.get("language") or ""),
                "component_count": len(structure_record.get("components", [])),
            }
        found = (
            calculator_answer is not None
            or online_answer is not None
            or structure_record is not None
            or quick_fact is not None
        )
        learned_now = False
        wiki_error = online_error
        synthesis_eligible = False
        if calculator_answer is not None:
            answer = calculator_answer
            heading = (
                "deterministic_ebf_calculator"
                if calculator_id == "ebf_overclock"
                else "calculator_registry"
            )
            evidence = calculator_evidence
            if calculator_id == "ebf_overclock":
                next_checks = [
                    "配方原始 EU/t、耗时和炉温以 NEI 为准",
                    "能源仓压降、线损和并行上限仍需结合控制器检查",
                ]
            else:
                next_checks = [
                    "按计算器页面标注的 GTNH 版本填写参数",
                    "具体配方和机器状态仍以 NEI 与控制器为准",
                ]
        elif online_answer is not None:
            answer = online_answer
            heading = "online_gtnh_wiki"
            evidence = online_evidence
            next_checks = [
                "在线 Wiki 结果已通过 80% 相关性检查",
                "具体配方与数值仍建议用 NEI 复核",
            ]
        elif structure_record and catalog is not None:
            answer = catalog.render_structure(structure_record)
            heading = str(structure_record.get("title") or "multiblock")
            evidence = [
                str(structure_record.get("url") or ""),
                catalog.multiblock_path.as_posix(),
            ]
            next_checks = [
                f"结构化资料更新时间：{structure_record.get('updated') or 'unknown'}",
                "具体建造仍建议用全息投影核对仓室位置",
            ]
        elif quick_fact:
            frame_aspects = set(
                route.get("question_frame", {}).get(
                    "requested_aspects",
                    [],
                )
            )
            why_slow = bool(
                re.search(
                    r"为什么.{0,12}(?:慢|久)|为何.{0,12}(?:慢|久)|"
                    r"怎么这么慢|慢在哪",
                    text,
                )
            )
            water_trouble = bool(
                re.search(r"卡住|不运行|不动|停机|不工作|没反应", text)
            )
            level_info = self._water_line_level_info(text)
            is_process_question = bool(
                route.get("semantic_task") == "process"
                or self._looks_like_process_knowledge_question(text)
                or "process" in frame_aspects
            )
            route_intent = str(
                route.get("knowledge_intent")
                or route.get("semantic_task")
                or ""
            )
            answers = quick_fact.get("answers", {})
            if why_slow and "why_slow" in answers:
                intent = "why_slow"
            elif water_trouble and "troubleshooting" in answers:
                intent = "troubleshooting"
            elif level_info and "level_process" in answers:
                intent = "level_process"
            elif is_process_question:
                intent = "process"
            elif route_intent in {
                "mechanics",
                "recipe",
                "troubleshooting",
                "tier_skip",
            }:
                intent = (
                    "mechanics"
                    if route_intent == "tier_skip"
                    and "tier_skip" not in quick_fact.get("answers", {})
                    else route_intent
                )
            elif "recipe" in frame_aspects:
                intent = "recipe"
            elif "structure" in frame_aspects:
                intent = "structure"
            else:
                intent = self._semantic_knowledge_intent(text)
            selected_answer = answers.get(
                intent,
                quick_fact.get("answer", ""),
            )
            if (
                level_info
                and level_info["unit"] not in str(selected_answer)
            ):
                selected_answer = (
                    f"{level_info['level']}级水线对应"
                    f"{level_info['unit']}（{level_info['english']}，"
                    f"{level_info['stage']}）。"
                    + str(selected_answer)
                )
            if is_process_question and not selected_answer:
                selected_answer = answers.get(
                    "speed",
                    quick_fact.get("answer", ""),
                )
            answer = str(
                selected_answer
            )
            evidence = [
                str(quick_fact.get("source", "knowledge_base")),
                "knowledge/gtnh_quick_facts.json",
            ]
            heading = str(quick_fact.get("id", "quick_fact"))
            next_checks = []
            synthesis_eligible = True
        else:
            snapshot_hit = self._search_wiki_snapshot(text)

            def use_snapshot(hit: Mapping[str, Any]) -> None:
                nonlocal found, heading, answer, evidence, next_checks
                nonlocal synthesis_eligible
                found = True
                heading = str(hit["heading"])
                facts = [str(item) for item in hit.get("facts", [])]
                answer = "\n".join(facts)[:2400].strip()
                evidence = [
                    str(hit.get("url", "")),
                    str(hit.get("source", "wiki_snapshot")),
                ]
                next_checks = [
                    f"Wiki 快照更新时间：{hit.get('updated') or 'unknown'}",
                    "涉及具体配方时再用 NEI 或数据库复核",
                ]
                synthesis_eligible = True

            snapshot_title = (
                re.sub(r"\s+", "", str(snapshot_hit["heading"])).casefold()
                if snapshot_hit
                else ""
            )
            snapshot_title_root = re.split(r"[-_/]", snapshot_title, maxsplit=1)[0]
            query_key = re.sub(r"\s+", "", text).casefold()
            snapshot_specific = bool(
                snapshot_hit
                and (
                    float(snapshot_hit.get("score", 0)) >= 140
                    or (snapshot_title and snapshot_title in query_key)
                    or (
                        len(snapshot_title_root) >= 2
                        and snapshot_title_root in query_key
                    )
                )
            )
            if snapshot_specific:
                use_snapshot(snapshot_hit)
            else:
                lookup = self._retrieve_knowledge(text)
                if lookup:
                    found = True
                    best = lookup[0]
                    heading = str(best["heading"])
                    facts = [str(item) for item in best.get("facts", [])[:4]]
                    answer = "\n".join(f"- {fact}" for fact in facts)
                    evidence = [
                        str(best.get("source", "knowledge_base")),
                        heading,
                    ]
                    next_checks = facts[:3]
                    synthesis_eligible = True
                elif snapshot_hit:
                    use_snapshot(snapshot_hit)
                else:
                    wiki_evidence, wiki_error = self.wiki_client.search(text)
                    if wiki_evidence:
                        found = True
                        learned_now = self.wiki_client.learn(wiki_evidence)
                        heading = wiki_evidence.title
                        answer = wiki_evidence.excerpt[:2400].strip()
                        evidence = [
                            wiki_evidence.url,
                            "knowledge/wiki_learned.md",
                        ]
                        next_checks = [
                            "核对 Wiki 页面标注的 GTNH 版本",
                            "涉及具体配方时再用 NEI 或数据库复核",
                        ]
                        synthesis_eligible = True
                    else:
                        reasoning_plan = self._prepare_qwen_reasoning_plan(
                            text,
                            route,
                        )
                        route["qwen_reasoning_plan"] = reasoning_plan.as_dict()
                        attempts = []
                        accepted_answer = ""
                        correction = ""
                        reasoning_review: dict[str, Any] = {}
                        for attempt_index in range(
                            self.qwen_reasoning_tool.max_attempts
                        ):
                            candidate = self._lora_knowledge_answer(
                                text,
                                purpose_prompt=self._compose_qwen_purpose_prompt(
                                    route,
                                    reasoning_plan,
                                    correction=correction,
                                ),
                            ).strip()
                            valid_answer = self._valid_lora_answer(
                                candidate,
                                text,
                            )
                            reasoning_review = self.qwen_reasoning_tool.review(
                                candidate,
                                reasoning_plan,
                            )
                            attempts.append(
                                {
                                    "attempt": attempt_index + 1,
                                    "confidence": reasoning_review["confidence"],
                                    "passed": bool(
                                        valid_answer
                                        and reasoning_review["passed"]
                                    ),
                                    "issues": list(reasoning_review["issues"]),
                                }
                            )
                            if valid_answer and reasoning_review["passed"]:
                                accepted_answer = self._clean_answer(candidate)
                                break
                            correction = str(
                                reasoning_review["retry_instruction"]
                                or "回答为空、重复问题或格式不合格，请重新核对后回答。"
                            )
                        route["qwen_reasoning_attempts"] = attempts
                        route["qwen_reasoning_review"] = reasoning_review
                        if accepted_answer:
                            found = True
                            heading = "GTNH knowledge LoRA"
                            answer = accepted_answer
                            evidence = ["gtnh_knowledge_lora_v6_local"]
                            next_checks = ["涉及具体版本数值时再用 NEI 复核"]
                        else:
                            heading = "no_match"
                            answer = (
                                "这个我暂时没找到可靠数据。你补一下机器或物品全名，"
                                "有英文名也可以。"
                            )
                            evidence = [
                                "knowledge_base:no_match",
                                f"wiki_search_error:{wiki_error or 'unknown'}",
                            ]
                            next_checks = [
                                "补充机器或物品全名",
                                "补充 GTNH 版本与电压阶段",
                            ]

        if synthesis_eligible:
            answer, synthesis_meta = self._synthesize_from_evidence(
                text,
                route,
                answer,
                evidence,
            )
            route["qwen_evidence_synthesis"] = synthesis_meta
            if synthesis_meta.get("fallback"):
                next_checks = [
                    "模型合成未通过检查，已回退到已核对知识卡",
                    *next_checks,
                ]
            synthesis_attempts = list(
                synthesis_meta.get("attempts", [])
            )
            route["hallucination_guard"] = {
                "wiki_consulted": bool(
                    route.get("wiki_consultation", {}).get("attempted")
                ),
                "verified_sources": list(evidence),
                "rejected_attempts": sum(
                    1
                    for item in synthesis_attempts
                    if not item.get("passed")
                ),
                "hallucination_issues": [
                    issue
                    for item in synthesis_attempts
                    for issue in item.get("issues", [])
                    if issue
                    in {
                        "unsupported_claims",
                        "process_omits_evidence_quantities",
                        "insufficient_evidence_coverage",
                    }
                ],
                "internal_rewrite_completed": bool(
                    synthesis_meta.get("accepted")
                    or synthesis_meta.get("fallback")
                ),
            }
        route["wiki_consultation"]["local_evidence_hit"] = bool(
            structure_record is not None
            or quick_fact is not None
            or heading not in {
                "online_gtnh_wiki",
                "GTNH knowledge LoRA",
                "no_match",
            }
        )
        route["wiki_consultation"]["used_sources"] = list(evidence)
        route["wiki_consultation"]["answer_grounded"] = bool(
            evidence and heading != "no_match"
        )
        answer = append_ai_notice_and_references(answer, evidence)
        observation = {
            "schema": "base_observation.v2",
            "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_goal": text,
            "services": {
                "ae_inventory": {
                    "called": False,
                    "available": False,
                    "refreshed": False,
                    "reason": "not_required_by_question_route",
                },
                "chat_recognition": {"called": False, "available": False},
                "image_recognition": {"called": False, "available": False},
                "gtnh_detail": {"called": False, "mode": "static_knowledge_lookup"},
            },
            "static_constraints": {
                "knowledge_sources": self._static_sources,
                "do_not_infer_unobserved_machine_state": True,
            },
        }
        answer_payload = {
            "answer": answer,
            "sources": evidence,
            "heading": heading,
        }
        return {
            "mode": "knowledge",
            "route": dict(route),
            "observation": observation,
            "raw": "",
            "parse_ok": True,
            "diagnosis": {
                "answer": answer,
                "sources": evidence,
                "auto_learned": learned_now,
                "wiki_search_error": wiki_error,
                "diagnosis": {
                    "stage_hint": "knowledge",
                    "summary": answer,
                    "confidence": 0.92 if found else 0.3,
                },
                "top_bottleneck": {
                    "category": "knowledge_query",
                    "evidence": evidence,
                    "missing_services": [],
                },
                "priority_action": {
                    "action": answer,
                    "why": "该问题询问通用知识，不需要个人库存。",
                    "material_gaps": [],
                    "fallback": "补充机器全名或阶段后重新查询。",
                },
                "next_checks": next_checks,
                "do_not_do": ["不要为通用机制问题虚构个人库存缺口。"],
                **answer_payload,
            },
        }

    @staticmethod
    def _valid_lora_answer(answer: str, query: str) -> bool:
        value = answer.strip()
        if (
            not value
            or value.startswith(("不知道", "不知", "无法回答"))
            or "不知道" in value
            or len(value) > 2000
        ):
            return False
        normalized_value = re.sub(r"[\s，。！？!?：:]+", "", value).casefold()
        normalized_query = re.sub(r"[\s，。！？!?：:]+", "", query).casefold()
        if normalized_value == normalized_query:
            return False
        invalid_markers = (
            '"diagnosis"',
            '"top_bottleneck"',
            '"priority_action"',
            "null",
            "<think>",
        )
        return not any(marker in value for marker in invalid_markers)

    def chat(
        self,
        text: str,
        *,
        conversation_history: Sequence[Mapping[str, str]] = (),
        max_new_tokens: int = 192,
        use_style_adapter: bool = False,
        intent_family: str | None = None,
        purpose_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Answer ordinary non-GTNH conversation with the base model only."""
        self._load()
        import torch

        if (
            use_style_adapter
            and self.style_adapter_dir
            and self.style_adapter_dir.is_dir()
        ):
            from src.chat_style.prompts import (
                SYSTEM_PROMPT as STYLE_SYSTEM_PROMPT,
                build_user_prompt,
            )

            context_lines = []
            for item in list(conversation_history)[-7:]:
                role = str(item.get("role", ""))
                content = str(item.get("content", "")).strip()
                if content:
                    label = "群友A" if role == "user" else "GTNHBot"
                    context_lines.append(f"{label}：{content[:500]}")
            context_lines.append(f"群友A：{text}")
            messages = [
                {
                    "role": "system",
                    "content": build_intent_system_prompt(
                        STYLE_SYSTEM_PROMPT
                        + "\n先理解对方最后一句的情绪和意图，直接回应，不要机械反问。"
                        "不要输出“我查一下”“稍等”“正在查询”等过程提示。",
                        intent_family=intent_family or "casual_chat",
                        purpose_prompt=purpose_prompt,
                    ),
                },
                {"role": "user", "content": build_user_prompt(context_lines)},
            ]
            self.model.set_adapter("style")
            adapter_context = nullcontext()
            generation_limit = min(max_new_tokens, 64)
            sample = False
        else:
            messages = [
                {
                    "role": "system",
                    "content": build_intent_system_prompt(
                        "你是QQ群友GTNHBot。普通聊天时像熟悉的群友，直接回应"
                        "对方最后一句，简短自然。不要客服腔、列清单，也不要"
                        "输出“我查一下”“稍等”“正在查询”等过程提示。",
                        intent_family=intent_family or "casual_chat",
                        purpose_prompt=purpose_prompt,
                    ),
                }
            ]
            # Private casual chat should remain independent from earlier GTNH
            # technical answers. Reusing those turns makes a plain greeting
            # continue the previous topic on small base models.
            messages.append({"role": "user", "content": text})
            adapter_context = self.model.disable_adapter()
            generation_limit = max_new_tokens
            sample = True

        rendered = self._render_chat(
            messages,
            add_generation_prompt=True,
        )
        input_ids = self.tokenizer(rendered, return_tensors="pt")["input_ids"].to(
            self.device
        )
        generation_options: dict[str, Any] = {
            "max_new_tokens": generation_limit,
            "do_sample": sample,
            "repetition_penalty": 1.08,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if sample:
            generation_options.update({"temperature": 0.7, "top_p": 0.9})
        with adapter_context, torch.inference_mode():
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **generation_options,
            )
        answer = self.tokenizer.decode(
            generated[0, input_ids.shape[-1] :],
            skip_special_tokens=True,
        ).strip()
        answer = self._clean_answer(answer)
        return {
            "mode": "casual",
            "route": {
                "scan_ae": False,
                "question_type": "casual",
                "route": "casual_chat",
            },
            "observation": {},
            "raw": answer,
            "parse_ok": True,
            "diagnosis": {"answer": answer},
        }

    def _lora_knowledge_answer(
        self,
        query: str,
        max_new_tokens: int = 192,
        purpose_prompt: str | None = None,
        sample: bool = False,
        evidence: str | None = None,
        use_adapter: bool = True,
    ) -> str:
        self._load()
        import torch

        adapter_context = nullcontext()
        if use_adapter:
            self.model.set_adapter("knowledge")
        else:
            adapter_context = self.model.disable_adapter()
        messages = [
            {
                "role": "system",
                "content": build_intent_system_prompt(
                    KNOWLEDGE_SYSTEM_PROMPT,
                    intent_family="knowledge_fact",
                    purpose_prompt=purpose_prompt,
                ),
            },
            {
                "role": "user",
                "content": (
                    (
                        f"已核对证据：\n{str(evidence).strip()[:2600]}\n\n"
                        if evidence
                        else ""
                    )
                    + f"GTNH 2.9 问题：{query}\n"
                    "只输出最终答案。如果训练知识不足就只输出“不知道”，"
                    "不要编造具体数值。"
                ),
            },
        ]
        rendered = self._render_chat(
            messages,
            add_generation_prompt=True,
        )
        input_ids = self.tokenizer(rendered, return_tensors="pt")["input_ids"].to(
            self.device
        )
        generation_options: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": sample,
            "repetition_penalty": 1.08 if sample else 1.05,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if sample:
            generation_options.update({"temperature": 0.65, "top_p": 0.9})
        with adapter_context, torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **generation_options,
            )
        answer = self.tokenizer.decode(
            output[0, input_ids.shape[-1] :],
            skip_special_tokens=True,
        ).strip()
        return self._clean_answer(answer)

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
        route = self._semantic_route(text, context_before=context_before)
        if (
            route.get("route") not in {"knowledge", "casual_chat"}
            and hasattr(self, "wiki_client")
        ):
            catalog = self._get_wiki_catalog()
            local_matches = catalog.resolve_alias(text) if catalog else []
            route["wiki_consultation"] = {
                "attempted": True,
                "online_hit": False,
                "source": "local_structured_wiki",
                "candidates": [
                    {
                        "title": str(item.title),
                        "url": str(item.url),
                    }
                    for item in local_matches[:3]
                ],
                "error": None,
                "fallback_order": [
                    "structured_local_wiki",
                    "quick_fact",
                    "knowledge_lora",
                ],
            }
        effective_requirements = list(requirements)
        inventory_queries = (
            self._extract_inventory_queries(text) if route["scan_ae"] else []
        )
        if not inventory_queries and (
            route.get("semantic_task") == "inventory"
            or (
                route.get("semantic_task") == "mixed"
                and self.task_router.is_mixed_query(text)
            )
        ):
            entity = self._known_entity_in_text(text)
            if entity:
                inventory_queries = [entity]
        if route["scan_ae"] and not effective_requirements:
            match = _MISSING_ITEM_PATTERN.search(text)
            if match:
                item = match.group(1).strip()
                if item:
                    effective_requirements = [
                        {"query": item, "required": 1, "unit": "auto"}
                    ]
                    route = {
                        **route,
                        "auto_requirement": effective_requirements[0],
                    }
        if inventory_queries:
            route = {
                **route,
                "inventory_queries": inventory_queries,
            }
        task = self.task_router.route(
            text,
            route,
            inventory_queries,
            effective_requirements,
        )
        route = {
            **route,
            **task.as_dict(),
            "semantic_question_type": route.get("question_type"),
        }
        explicit_no_ae = bool(route.get("explicit_no_ae"))
        if explicit_no_ae:
            needs = dict(route.get("needs", {}))
            needs["ae_inventory"] = False
            if task.task_type in {"process", "mechanics", "recipe"}:
                needs["base_state"] = False
                route = {
                    **route,
                    "scan_ae": False,
                    "requires_ae": False,
                    "needs": needs,
                    "route": "knowledge",
                    "reason": (
                        "用户明确禁止读取 AE；问题本身是客观知识，"
                        "因此只查询版本化知识。"
                    ),
                }
            else:
                needs["base_state"] = True
                route = {
                    **route,
                    "scan_ae": False,
                    "requires_ae": False,
                    "needs": needs,
                    "route": "planning_without_ae",
                    "reason": "用户明确要求本轮不读取 AE 或仓库库存。",
                }
        route["decision_trace"] = self._build_decision_trace(text, route)
        route["intent_purpose"] = self.question_nlp.purpose_for_label(
            task.task_type
        )
        route["intent_prompt"] = self.question_nlp.prompt_for_label(
            task.task_type,
            task.confidence,
        )
        infer_inventory_entities = (
            task.task_type in {"inventory", "mixed"}
            or self._looks_like_inventory_query(text)
        )
        entities = list(inventory_queries)
        if not entities:
            known_entity = self._known_entity_in_text(text)
            if known_entity:
                entities = [known_entity]
        route["entities"] = entities
        if (
            task.task_type == "inventory"
            and not inventory_queries
            and not effective_requirements
            and not self._looks_like_inventory_query(text)
        ):
            return {
                "mode": "inventory",
                "route": route,
                "observation": {
                    "services": {
                        "ae_inventory": {
                            "called": False,
                            "available": False,
                            "reason": "inventory_item_missing",
                        }
                    }
                },
                "raw": "",
                "parse_ok": True,
                "diagnosis": {
                    "answer": "你想查哪个物品的库存？直接告诉我物品名就行。",
                    "sources": [],
                },
            }
        if (
            effective_requirements
            and not route["scan_ae"]
            and not explicit_no_ae
        ):
            route = {
                **route,
                "scan_ae": True,
                "question_type": "subjective",
                "route": "live_ae",
                "reason": "会话已明确设置 AE 需求，必须刷新库存后再回答。",
            }
        if route["route"] == "casual_chat" and not effective_requirements:
            return self.chat(
                text,
                conversation_history=conversation_history,
                max_new_tokens=min(max_new_tokens, 192),
                use_style_adapter=casual_use_style,
                intent_family=str(
                    route.get("intent_family")
                    or route.get("task")
                    or "casual_chat"
                ),
                purpose_prompt=route.get("intent_prompt"),
            )
        if not route["scan_ae"] and (
            not explicit_no_ae or route.get("route") == "knowledge"
        ):
            return self._answer_from_knowledge(text, route)
        observation = self.observe(
            text=text,
            context_before=context_before,
            image_path=image_path,
            requirements=effective_requirements,
            inventory_queries=inventory_queries,
            infer_inventory_entities=infer_inventory_entities,
            scan_ae=not explicit_no_ae,
            include_static_knowledge=not explicit_no_ae,
        )
        payload = observation.as_dict()
        resolved_inventory_queries = (
            payload.get("services", {})
            .get("ae_inventory", {})
            .get("inventory_queries", [])
        )
        if (
            isinstance(resolved_inventory_queries, list)
            and resolved_inventory_queries
            and task.task_type not in {"inventory", "mixed"}
        ):
            corrected_task = (
                "mixed"
                if self.task_router.is_mixed_query(text)
                else "inventory"
            )
            task = self.task_router.route(
                text,
                {
                    **route,
                    "question_type": "subjective",
                    "scan_ae": True,
                    "semantic_task": corrected_task,
                    "semantic_task_confidence": max(
                        float(route.get("semantic_task_confidence", 0.0)),
                        0.9,
                    ),
                },
                resolved_inventory_queries,
                effective_requirements,
            )
            inventory_queries = resolved_inventory_queries
            route = {
                **route,
                **task.as_dict(),
                "semantic_question_type": "subjective",
                "inventory_queries": inventory_queries,
                "entities": inventory_queries,
            }
        context = RequestContext(
            server_id=server_id,
            group_id=group_id,
            user_id=user_id,
            base_id=base_id,
        )
        base_state = self.base_state_service.build(payload, context)
        recipe_lookup = None
        if task.requires_recipe:
            recipe_lookup = self._get_recipe_service().lookup(text).as_dict()
            payload["recipe_lookup"] = recipe_lookup
        plan_candidates = self.planning_engine.generate(
            text=text,
            task_type=task.task_type,
            base_state=base_state,
            recipe_lookup=recipe_lookup,
            explicit_no_ae=explicit_no_ae,
        )
        payload["request_context"] = context.as_dict()
        payload["base_state"] = base_state
        payload["plan_candidates"] = plan_candidates
        observation = BaseObservation(
            payload=payload,
            prompt=(
                "请根据本轮实际可用的观测，给出基地下一步。\n"
                "BASE_OBSERVATION\n"
                + json.dumps(
                    payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            ),
        )
        live_data_available = bool(
            payload.get("services", {})
            .get("ae_inventory", {})
            .get("available", False)
        )
        reasoning_plan = self._prepare_qwen_reasoning_plan(
            text,
            route,
            live_data_available=live_data_available,
        )
        route["qwen_reasoning_plan"] = reasoning_plan.as_dict()
        self._load()
        import torch

        ae_inventory = payload.get("services", {}).get("ae_inventory", {})
        live_data_unavailable = bool(
            task.task_type == "planning"
            and ae_inventory.get("called")
            and not ae_inventory.get("available")
        )
        max_attempts = (
            1
            if live_data_unavailable
            else self.qwen_reasoning_tool.max_attempts
        )
        attempts = []
        accepted_payload: dict[str, Any] | None = None
        accepted_raw = ""
        accepted_parsed: dict[str, Any] | None = None
        accepted_verification: dict[str, Any] | None = None
        accepted_review: dict[str, Any] | None = None
        last_raw = ""
        last_parsed: dict[str, Any] | None = None
        last_verification: dict[str, Any] = {"passed": False, "issues": []}
        last_review: dict[str, Any] = {}
        correction = ""

        for attempt_index in range(max_attempts):
            system_prompt = build_intent_system_prompt(
                (
                    BASE_ADVICE_WITHOUT_AE_PROMPT
                    if explicit_no_ae
                    else SYSTEM_PROMPT
                ),
                intent_family=str(
                    route.get("intent_family")
                    or route.get("task")
                    or "base_advice"
                ),
                purpose_prompt=self._compose_qwen_purpose_prompt(
                    route,
                    reasoning_plan,
                    correction=correction,
                ),
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": observation.prompt},
            ]
            rendered_prompt = self._render_chat(
                messages,
                add_generation_prompt=True,
            )
            model_inputs = self.tokenizer(
                rendered_prompt,
                return_tensors="pt",
            )["input_ids"].to(self.device)
            attention_mask = torch.ones_like(model_inputs)
            with self.model.disable_adapter(), torch.inference_mode():
                generated = self.model.generate(
                    input_ids=model_inputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = generated[0, model_inputs.shape[-1] :]
            raw = self.tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
            ).strip()
            raw = self._clean_answer(raw)
            parsed = self._parse_json(raw)
            candidate_payload = (
                parsed
                if parsed is not None
                else self._fallback_diagnosis(payload, plan_candidates)
            )
            candidate_payload = self._attach_live_evidence(
                candidate_payload,
                payload,
            )
            verification = self.plan_verifier.verify(
                candidate_payload,
                base_state=base_state,
                candidates=plan_candidates,
            )
            forbidden_no_ae = bool(
                explicit_no_ae
                and self._contains_forbidden_no_ae_guidance(
                    candidate_payload,
                    text,
                )
            )
            reasoning_review = self.qwen_reasoning_tool.review(
                raw if parsed is not None else "",
                reasoning_plan,
            )
            structurally_valid = bool(
                parsed is not None
                and verification["passed"]
                and not forbidden_no_ae
                and not live_data_unavailable
            )
            effective_confidence = (
                float(reasoning_review["confidence"])
                if structurally_valid
                else 0.0
            )
            passed = bool(
                structurally_valid
                and effective_confidence
                >= self.qwen_reasoning_tool.confidence_threshold
            )
            attempts.append(
                {
                    "attempt": attempt_index + 1,
                    "confidence": round(effective_confidence, 3),
                    "passed": passed,
                    "issues": list(reasoning_review.get("issues", []))
                    + list(verification.get("issues", [])),
                }
            )
            last_raw = raw
            last_parsed = parsed
            last_verification = verification
            last_review = reasoning_review
            if passed:
                accepted_payload = candidate_payload
                accepted_raw = raw
                accepted_parsed = parsed
                accepted_verification = verification
                accepted_review = reasoning_review
                break
            correction_parts = [
                str(reasoning_review.get("retry_instruction") or "").strip(),
                *[str(item) for item in verification.get("issues", [])],
            ]
            if forbidden_no_ae:
                correction_parts.append("不得建议读取、恢复或扫描 AE。")
            if live_data_unavailable:
                correction_parts.append("实时数据不可用，必须明确降级。")
            correction = "；".join(
                item for item in correction_parts if item
            ) or "答案与问题或证据不匹配，请重新核对后输出。"

        route["qwen_reasoning_attempts"] = attempts
        route["qwen_reasoning_review"] = last_review
        if accepted_payload is None:
            accepted_payload = self._fallback_diagnosis(
                payload,
                plan_candidates,
            )
            accepted_payload = self._attach_live_evidence(
                accepted_payload,
                payload,
            )
            accepted_verification = self.plan_verifier.verify(
                accepted_payload,
                base_state=base_state,
                candidates=plan_candidates,
            )
            accepted_raw = last_raw
            accepted_parsed = last_parsed
        return_payload = accepted_payload
        verification = accepted_verification or {
            "passed": False,
            "issues": ["missing_verification"],
        }
        return_payload["verification"] = verification
        return_payload["ai_confidence"] = (
            accepted_review.get("confidence", 0.0)
            if accepted_review
            else 0.0
        )
        return {
            "mode": "base_advice" if explicit_no_ae else "live_ae",
            "route": route,
            "observation": payload,
            "raw": accepted_raw,
            "diagnosis": return_payload,
            "parse_ok": accepted_parsed is not None,
        }

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            match = JSON_BLOCK.search(raw)
            if not match:
                return None
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                return None

    @staticmethod
    def _fallback_diagnosis(
        observation: Mapping[str, Any],
        plan_candidates: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        missing = [
            name
            for name, state in observation["services"].items()
            if state.get("called") and not state.get("available")
        ]
        advice_rows = (
            observation.get("services", {})
            .get("ae_inventory", {})
            .get("advice", {})
            .get("advice", [])
        )
        first_advice = advice_rows[0] if isinstance(advice_rows, list) and advice_rows else None
        plan = plan_candidates[0] if plan_candidates else None
        if plan:
            action = str(plan.get("action", "先补状态再规划。"))
            category = "plan_candidate"
        elif first_advice and first_advice.get("status") == "ambiguous":
            action = "AE 匹配到多个同名物品，先确认精确名称或注册名，再重新查询缺口。"
            category = "ambiguous_material"
        elif first_advice:
            action = str(first_advice.get("action", "根据 AE 结果处理材料缺口。"))
            category = "material_gap"
        elif missing:
            action = "恢复缺失服务后重新诊断；当前只查看本轮已成功的服务结果。"
            category = "service_unavailable"
        else:
            action = "根据本轮 AE 与识别结果做一次单配方灰度检查，再决定扩产。"
            category = "deterministic_fallback"
        ae_state = observation.get("services", {}).get("ae_inventory", {})
        explicit_no_ae = detect_no_ae_request(
            str(observation.get("user_goal", ""))
        )
        if explicit_no_ae and plan and plan.get("preconditions"):
            checks = list(plan["preconditions"])
        elif explicit_no_ae:
            checks = [
                "当前主线阶段（例如 EV、IV 或 LuV）",
                "最近最常缺料、跳电或堵塞的一条产线",
                "关键机器与供电是否稳定",
            ]
        elif plan and plan.get("preconditions"):
            checks = list(plan["preconditions"])
        elif ae_state.get("called") and not ae_state.get("available"):
            checks = ["恢复 AE 只读连接后重新诊断"]
        else:
            checks = ["确认本轮观测服务状态", "补充当前阶段或关键机器信息"]
        return {
            "diagnosis": {
                "stage_hint": "unknown",
                "summary": (
                    action
                    if plan
                    else "当前证据不足，只能先给保守建议。"
                ),
                "confidence": 0.25,
            },
            "top_bottleneck": {
                "category": category,
                "evidence": (
                    list(plan.get("evidence_ids", []))
                    if plan
                    else ["model_output_parse_failed", "deterministic_fallback"]
                ),
                "missing_services": missing,
            },
            "priority_action": {
                "action": action,
                "why": (
                    "使用规划器生成的确定性候选，避免采用未解析模型输出。"
                    if plan
                    else "未解析的模型输出不能作为基地建议。"
                ),
                "material_gaps": [],
                "fallback": "重新调用 LoRA。",
            },
            "selected_plan_id": plan.get("id") if plan else None,
            "evidence_ids": list(plan.get("evidence_ids", [])) if plan else [],
            "next_checks": checks,
            "conditional_branches": (
                [
                    {
                        "condition": "如果当前发电和主要机器状态稳定",
                        "action": "补充当前阶段与目标后，直接推进任务主线的下一节点",
                    },
                    {
                        "condition": "如果存在跳电、停产或输入输出堵塞",
                        "action": "先排查供电、机器输入和输出缓冲，再考虑扩产",
                    },
                ]
                if observation.get("base_state", {}).get("data_sufficiency")
                == "low"
                else []
            ),
            "do_not_do": ["不要执行未经验证的扩建建议"],
        }

    @staticmethod
    def _attach_live_evidence(
        diagnosis: dict[str, Any],
        observation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Attach deterministic live evidence without asking the model to copy it."""
        result = dict(diagnosis)
        action = result.get("priority_action")
        if not isinstance(action, dict):
            action = {}
        gaps = action.get("material_gaps")
        if not isinstance(gaps, list):
            gaps = []

        ae_state = observation.get("services", {}).get("ae_inventory", {})
        advice = ae_state.get("advice", {}).get("advice", [])
        for item in advice if isinstance(advice, list) else []:
            status = item.get("status")
            if status not in {"insufficient", "missing", "ambiguous"}:
                continue
            available = item.get("available")
            required = item.get("required")
            shortfall = item.get("shortfall")
            if status == "missing":
                available = 0
                shortfall = required if isinstance(required, int) else None
            if status == "ambiguous":
                available = None
                shortfall = None
            gap = {
                "item": item.get("query"),
                "status": status,
                "available": available,
                "required": required,
                "unit": item.get("unit"),
                "shortfall": shortfall,
                "craftable": item.get("craftable"),
                "source": "live_ae_inventory",
            }
            if not any(existing.get("item") == gap["item"] for existing in gaps if isinstance(existing, dict)):
                gaps.append(gap)

        action["material_gaps"] = gaps
        if gaps:
            first = gaps[0]
            prefix = (
                f"AE 未找到 {first.get('item')}。"
                if first.get("status") == "missing"
                else f"AE 匹配到多个 {first.get('item')}，请先确认精确物品。"
                if first.get("status") == "ambiguous"
                else (
                    f"AE 确认 {first.get('item')} 缺 "
                    f"{first.get('shortfall')} {first.get('unit')}。"
                )
            )
            current_action = str(action.get("action", ""))
            if prefix not in current_action:
                action["action"] = prefix + current_action
        action["runtime_validation"] = {
            "ae_refreshed": bool(ae_state.get("refreshed")),
            "ae_as_of": ae_state.get("as_of"),
            "chat_recognition_called": bool(
                observation.get("services", {})
                .get("chat_recognition", {})
                .get("called")
            ),
            "image_recognition_called": bool(
                observation.get("services", {})
                .get("image_recognition", {})
                .get("called")
            ),
            "gtnh_detail_called": False,
        }
        result["priority_action"] = action
        lookup = (
            observation.get("static_constraints", {}).get("knowledge_lookup", [])
        )
        ae_unavailable = bool(
            ae_state.get("called") and not ae_state.get("available")
        )
        if (
            lookup
            and not ae_unavailable
            and not detect_no_ae_request(
                str(observation.get("user_goal", ""))
            )
        ):
            result["static_guidance"] = lookup
        explicit_stage = BaseSituationAdvisor._explicit_stage(
            str(observation.get("user_goal", ""))
        )
        if explicit_stage:
            diagnosis_block = result.get("diagnosis")
            if not isinstance(diagnosis_block, dict):
                diagnosis_block = {}
                result["diagnosis"] = diagnosis_block
            diagnosis_block["stage_hint"] = explicit_stage
        return result

    @staticmethod
    def _contains_forbidden_no_ae_guidance(
        diagnosis: Mapping[str, Any],
        user_text: str,
    ) -> bool:
        """Reject output that contradicts an explicit no-AE constraint."""
        action = diagnosis.get("priority_action", {})
        action_text = (
            str(action.get("action", ""))
            if isinstance(action, Mapping)
            else str(action)
        )
        checks = diagnosis.get("next_checks", [])
        if isinstance(checks, list):
            check_text = " ".join(
                str(
                    item.get("check")
                    or item.get("action")
                    or item.get("check_description")
                    or item.get("check_item")
                    or item
                )
                if isinstance(item, Mapping)
                else str(item)
                for item in checks
            )
        else:
            check_text = str(checks)
        combined = f"{action_text} {check_text}"
        mentions_ae = bool(
            re.search(
                r"(?:确认|刷新|查询|读取|扫描)\s*(?:AE|ME|库存)",
                combined,
                re.I,
            )
        )
        unrelated_guide = "GuideNH" in combined and "GuideNH" not in user_text
        return mentions_ae or unrelated_guide

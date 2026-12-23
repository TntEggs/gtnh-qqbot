"""Small from-scratch NLP classifier that turns questions into Qwen prompts."""

from __future__ import annotations

import re
import unicodedata
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

_WORD = re.compile(r"[a-z0-9][a-z0-9_.+-]{1,}", re.I)
_CJK = re.compile(r"[\u4e00-\u9fff]+")
_SPACE = re.compile(r"\s+")
_CLAUSE_SPLIT = re.compile(r"[，。！？!?；;\n]+")
_AE_SOURCE = re.compile(
    r"(?<![a-z0-9])(?:ae2?|me)(?![a-z0-9])"
    r"|应用能源|基地库存|库存|仓库|存储系统|存储|物品总量",
    re.I,
)
_AE_NEGATION = re.compile(
    r"不要|不用|不需要|无需|不必|避免|不看|别查|不查|不读取|不扫描|"
    r"不访问|不刷新|别|甭|勿|停止|禁用|关闭|跳过|略过|"
    r"不(?!能|可|会|支持|允许|知道|确定|太|是|同|仅|只)"
)
_AE_INABILITY = re.compile(
    r"(?:读取|读|查看|查询|查|扫描|访问|连接|刷新|使用|用)"
    r"(?:不了|不到|不动)|不能|无法|没法|断了|坏了|挂了|连不上|"
    r"掉线|离线|不可用|没有连接"
)
_EXPLICIT_AE_DISABLE = re.compile(
    r"不要|不用|不需要|无需|不必|避免|不看|别|甭|勿|停止|禁用|关闭|"
    r"跳过|略过|不读取|不读|不查|不扫描|不访问|不刷新"
)
_AE_OPERATION = re.compile(
    r"读取|读|查看|看|查询|查|扫描|调用|访问|刷新|连接|使用|用"
)
_CONSTRAINT_META_QUESTION = re.compile(
    r"^(?:为什么|为何|是否|能不能|可不可以|要不要|需要不需要|用不用|是不是)"
)
_STATUS_CUE = re.compile(
    r"情况|状态|现状|怎么样|怎样|咋样|如何|好不好|是否正常|正常吗"
)
_PLANNING_CUE = re.compile(
    r"下一步|接下来|怎么发展|如何发展|先做|优先|规划|推进|路线|目标|该做"
)
_BASE_CONTEXT = re.compile(
    r"基地|家里|当前|目前|现在|机器|产线|工厂|库存|仓库|供电|电力"
)
_GTNH_DOMAIN_ANCHOR = re.compile(
    r"(?<![a-z0-9])"
    r"(?:gtnh|gregtech|gt\+\+|ae2?|nei|ebf|lcr|dtpf|qft|eoh|lsc|"
    r"lv|mv|hv|ev|iv|luv|zpm|uv|uhv|uev|uiv|umv|uxv)"
    r"(?![a-z0-9])"
    r"|工业高炉|高炉|放热壁炉|吸热冰箱|大冰箱|净化水线|净水线|净水厂|"
    r"离心中枢|部件装配线|部装|"
    r"超维度等离子锻炉|装配线|"
    r"能源仓|激光仓|反应堆|聚变|等离子|涡轮|锅炉|矿物处理|矿石处理|"
    r"洗矿|电解机|离心机|反应釜|搅拌机|研磨机|电弧炉|切割机|压缩机|"
    r"AE网络|自动合成|任务书|星门|太空电梯|量子计算机|纳米锻炉|碳纳米蜂群",
    re.I,
)
_CONTEXT_FOLLOWUP = re.compile(
    r"这个|那个|这台|那台|这条|那条|刚才|上面|前面|它|还是|所以|然后|"
    r"还差多少|要多少|怎么做|怎么弄|怎么回事|为什么|然后呢"
)

DEFAULT_LABELS = (
    "casual",
    "inventory",
    "mechanics",
    "mixed",
    "planning",
    "process",
    "recipe",
)
ACCESS_LABELS = (
    "no_access_ae",
    "access_ae",
)

PROMPTS = {
    "inventory": (
        "用户想知道自己当前 AE/仓库里的真实库存数量或是否存在。"
        "只依据本轮实时库存查询回答，不得把配方来源当成当前库存。"
    ),
    "planning": (
        "用户想根据当前基地状态决定下一步、排查瓶颈或故障。"
        "必须依据本轮基地状态、机器、库存和服务结果，不得猜测未观测状态。"
    ),
    "mechanics": (
        "用户想了解与个人存档无关的机器机制、结构、电压或并行。"
        "使用 GTNH 2.9 版本化知识回答，不扫描 AE。"
    ),
    "process": (
        "用户想了解通用加工耗时、运行速度、预热或吞吐优化。"
        "使用 GTNH 2.9、Wiki 和 NEI 数据回答，不扫描 AE，也不猜测个人产线状态。"
    ),
    "recipe": (
        "用户想了解物品配方、制作流程或材料来源。"
        "使用本地任务书、Wiki、NEI 或版本化知识回答，不扫描 AE。"
    ),
    "mixed": (
        "用户的问题同时需要静态知识和当前库存或基地状态。"
        "先取得知识结论，再结合实时数据计算缺口或可行性。"
    ),
    "casual": (
        "用户只是日常聊天，不需要 GTNH 数据。"
        "像熟悉的群友一样直接回应，不查询 AE 或知识库。"
    ),
}

REASONING_CHECKS = {
    "inventory": (
        "识别物品及其别名；确认问题在问当前库存而不是配方来源；"
        "按本轮实时数据给出数量和状态。"
    ),
    "planning": (
        "先区分静态知识和当前基地状态；确认本轮实际观测了哪些数据；"
        "只根据可用观测提出下一步，不猜测未读取的机器或库存。"
    ),
    "mechanics": (
        "先解析中文全名、英文名和缩写；确认问的是结构、电压、并行还是机制；"
        "优先使用本地快速事实，再使用版本化 Wiki。"
    ),
    "process": (
        "先解析具体机器及型号，避免通用别名误配；确认问题只需通用知识还是"
        "同时依赖实时状态；按“供电/维护→速度机制→超频代价→并行或替代路线”"
        "核对证据；先给可执行结论，不写成机器简介。"
    ),
    "recipe": (
        "先解析物品及别名；区分配方、来源和制作条件；"
        "配方数量和槽位优先使用 NEI 或本地版本化证据。"
    ),
    "mixed": (
        "先把问题拆成静态机制和实时状态两部分；分别取得证据后再合并；"
        "缺少实时数据时不得声称已经检查过库存或机器。"
    ),
    "casual": (
        "确认问题不含 GTNH 实体或机制；不调用库存和知识库；"
        "直接回应聊天内容。"
    ),
}


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return _SPACE.sub(" ", normalized.strip().casefold())


def detect_no_ae_request(text: str) -> bool:
    """Recognize a hard no-AE constraint across common Chinese word orders."""
    normalized = normalize_text(text)
    for clause in _CLAUSE_SPLIT.split(normalized):
        clause = clause.strip()
        if not clause or _CONSTRAINT_META_QUESTION.search(clause):
            continue
        if (
            _AE_INABILITY.search(clause)
            and not _EXPLICIT_AE_DISABLE.search(clause)
        ):
            continue
        sources = list(_AE_SOURCE.finditer(clause))
        negatives = list(_AE_NEGATION.finditer(clause))
        if not sources or not negatives:
            continue
        for source in sources:
            for negative in negatives:
                distance = abs(source.start() - negative.start())
                if distance > 24:
                    continue
                between = clause[
                    min(source.end(), negative.end()) :
                    max(source.start(), negative.start())
                ]
                operations = list(_AE_OPERATION.finditer(between))
                if (
                    source.group(0).casefold() in {"ae", "ae2", "me"}
                    and not operations
                    and not re.search(r"(?:不看|别查|不用|不要|停止|禁用)", clause)
                ):
                    continue
                return True
    return False


def access_policy_is_actionable(text: str) -> bool:
    """Exclude meta and inability questions from access-policy enforcement."""
    normalized = normalize_text(text)
    for clause in _CLAUSE_SPLIT.split(normalized):
        clause = clause.strip()
        if not clause:
            continue
        if _CONSTRAINT_META_QUESTION.search(clause):
            continue
        if (
            _AE_INABILITY.search(clause)
            and not _EXPLICIT_AE_DISABLE.search(clause)
        ):
            continue
        return True
    return False


def asks_current_base_state(text: str) -> bool:
    """Detect a direct current-state question without choosing the domain."""
    normalized = normalize_text(text)
    return bool(
        _STATUS_CUE.search(normalized)
        and _BASE_CONTEXT.search(normalized)
        and not _PLANNING_CUE.search(normalized)
    )


def has_gtnh_domain_anchor(text: str) -> bool:
    """Return whether text contains a high-precision GTNH domain anchor."""
    return bool(_GTNH_DOMAIN_ANCHOR.search(normalize_text(text)))


def assess_gtnh_topic(
    text: str,
    context_before: Sequence[str] = (),
    *,
    classifier_probability: float | None = None,
    classifier_threshold: float = 0.82,
) -> dict[str, Any]:
    """Fuse explicit anchors, contextual follow-ups and real-group evidence."""
    normalized = normalize_text(text)
    message_anchor = has_gtnh_domain_anchor(normalized)
    context_anchor = any(
        has_gtnh_domain_anchor(item) for item in list(context_before)[-4:]
    )
    contextual_followup = bool(
        context_anchor and _CONTEXT_FOLLOWUP.search(normalized)
    )
    probability = (
        float(classifier_probability)
        if classifier_probability is not None
        else None
    )
    classifier_hit = bool(
        probability is not None and probability >= classifier_threshold
    )
    if message_anchor:
        source = "message_anchor"
    elif contextual_followup:
        source = "context_followup"
    elif classifier_hit:
        source = "real_group_classifier"
    else:
        source = "none"
    return {
        "is_gtnh": source != "none",
        "source": source,
        "message_anchor": message_anchor,
        "context_anchor": context_anchor,
        "contextual_followup": contextual_followup,
        "classifier_probability": probability,
        "classifier_threshold": classifier_threshold,
    }


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    tokens: list[str] = []
    tokens.extend(_WORD.findall(normalized))
    for run in _CJK.findall(normalized):
        tokens.extend(run)
        tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
        tokens.extend(run[index : index + 3] for index in range(len(run) - 2))
    return tokens or ["<empty>"]


def hash_tokens(
    text: str,
    *,
    bucket_count: int = 65536,
) -> list[int]:
    values = []
    for token in tokenize(text):
        bucket = zlib.crc32((":" + token).encode("utf-8")) % bucket_count
        values.append(bucket)
    return values[:256]


class HashTextClassifier(torch.nn.Module):
    def __init__(
        self,
        *,
        bucket_count: int,
        embedding_dim: int,
        hidden_dim: int,
        label_count: int,
    ) -> None:
        super().__init__()
        self.embedding = torch.nn.EmbeddingBag(
            bucket_count,
            embedding_dim,
            mode="mean",
        )
        self.network = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(hidden_dim, label_count),
        )

    def forward(
        self,
        flat_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(self.embedding(flat_ids, offsets))


@dataclass(frozen=True)
class IntentPrompt:
    domain: str
    domain_confidence: float
    label: str
    intent_family: str
    confidence: float
    purpose: str
    prompt: str
    access_policy: str = "access_ae"
    access_confidence: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "domain_confidence": self.domain_confidence,
            "label": self.label,
            "intent_family": self.intent_family,
            "confidence": self.confidence,
            "purpose": self.purpose,
            "prompt": self.prompt,
            "access_policy": self.access_policy,
            "access_confidence": self.access_confidence,
        }


def _intent_family(label: str) -> str:
    if label == "inventory":
        return "inventory_query"
    if label == "planning":
        return "base_advice"
    if label in {"mechanics", "process", "recipe"}:
        return "knowledge_fact"
    if label == "mixed":
        return "mixed"
    return "casual_chat"


class QuestionNLP:
    def __init__(self, checkpoint_path: str | Path | None) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model: HashTextClassifier | None = None
        self.domain_model: HashTextClassifier | None = None
        self.access_model: HashTextClassifier | None = None
        self.labels: tuple[str, ...] = DEFAULT_LABELS
        self.domain_labels: tuple[str, ...] = ("casual", "gtnh")
        self.access_labels: tuple[str, ...] = ACCESS_LABELS
        self.config: dict[str, Any] = {}
        if self.checkpoint_path and self.checkpoint_path.is_file():
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            self.config = dict(checkpoint.get("config", {}))
            self.labels = tuple(checkpoint.get("labels", DEFAULT_LABELS))
            self.model = HashTextClassifier(
                bucket_count=int(self.config.get("bucket_count", 65536)),
                embedding_dim=int(self.config.get("embedding_dim", 64)),
                hidden_dim=int(self.config.get("hidden_dim", 96)),
                label_count=len(self.labels),
            )
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()
            if "domain_state_dict" in checkpoint:
                self.domain_labels = tuple(
                    checkpoint.get("domain_labels", ("casual", "gtnh"))
                )
                self.domain_model = HashTextClassifier(
                    bucket_count=int(self.config.get("bucket_count", 65536)),
                    embedding_dim=int(self.config.get("embedding_dim", 64)),
                    hidden_dim=int(self.config.get("hidden_dim", 96)),
                    label_count=len(self.domain_labels),
                )
                self.domain_model.load_state_dict(checkpoint["domain_state_dict"])
                self.domain_model.eval()
            if "access_state_dict" in checkpoint:
                self.access_labels = tuple(
                    checkpoint.get("access_labels", ACCESS_LABELS)
                )
                self.access_model = HashTextClassifier(
                    bucket_count=int(self.config.get("bucket_count", 65536)),
                    embedding_dim=int(self.config.get("embedding_dim", 64)),
                    hidden_dim=int(self.config.get("hidden_dim", 96)),
                    label_count=len(self.access_labels),
                )
                self.access_model.load_state_dict(checkpoint["access_state_dict"])
                self.access_model.eval()

    @property
    def available(self) -> bool:
        return self.model is not None

    @staticmethod
    def purpose_for_label(label: str) -> str:
        return PROMPTS.get(label, PROMPTS["casual"])

    @classmethod
    def prompt_for_label(
        cls,
        label: str,
        confidence: float,
        *,
        domain: str = "gtnh",
        domain_confidence: float = 1.0,
        access_policy: str = "access_ae",
        access_confidence: float = 0.0,
    ) -> str:
        return cls._build_prompt(
            label,
            confidence,
            domain=domain,
            domain_confidence=domain_confidence,
            access_policy=access_policy,
            access_confidence=access_confidence,
        )

    def classify_access(self, text: str) -> dict[str, Any]:
        """Predict whether this turn permits AE access."""
        if self.access_model is None:
            return {
                "available": False,
                "policy": "access_ae",
                "confidence": 0.0,
                "labels": list(self.access_labels),
            }
        ids = hash_tokens(
            text,
            bucket_count=int(self.config.get("bucket_count", 65536)),
        )
        flat = torch.tensor(ids, dtype=torch.long)
        offsets = torch.tensor([0], dtype=torch.long)
        with torch.inference_mode():
            probabilities = self.access_model(flat, offsets).softmax(dim=-1)[0]
        index = int(probabilities.argmax())
        return {
            "available": True,
            "policy": self.access_labels[index],
            "confidence": float(probabilities[index]),
            "labels": list(self.access_labels),
        }

    def classify(self, text: str) -> IntentPrompt:
        if not self.model:
            return IntentPrompt(
                domain="casual",
                domain_confidence=0.0,
                label="casual",
                intent_family="casual_chat",
                confidence=0.0,
                purpose=PROMPTS["casual"],
                prompt=self._build_prompt(
                    "casual",
                    0.0,
                    domain="casual",
                    domain_confidence=0.0,
                ),
                access_policy="access_ae",
                access_confidence=0.0,
            )
        ids = hash_tokens(
            text,
            bucket_count=int(self.config.get("bucket_count", 65536)),
        )
        flat = torch.tensor(ids, dtype=torch.long)
        offsets = torch.tensor([0], dtype=torch.long)
        with torch.inference_mode():
            probabilities = self.model(flat, offsets).softmax(dim=-1)[0]
            if self.domain_model is not None:
                domain_probabilities = self.domain_model(flat, offsets).softmax(
                    dim=-1
                )[0]
                domain_index = int(domain_probabilities.argmax())
                domain = self.domain_labels[domain_index]
                domain_confidence = float(domain_probabilities[domain_index])
            else:
                casual_index = self.labels.index("casual")
                noncasual = 1.0 - float(probabilities[casual_index])
                domain = "gtnh" if noncasual >= 0.5 else "casual"
                domain_confidence = max(noncasual, 1.0 - noncasual)
            if self.access_model is not None:
                access_probabilities = self.access_model(flat, offsets).softmax(
                    dim=-1
                )[0]
                access_index = int(access_probabilities.argmax())
                access_policy = self.access_labels[access_index]
                access_confidence = float(access_probabilities[access_index])
            else:
                access_policy = "access_ae"
                access_confidence = 0.0
        if domain == "casual":
            index = self.labels.index("casual")
        else:
            masked = probabilities.clone()
            masked[self.labels.index("casual")] = -1.0
            index = int(masked.argmax())
        label = self.labels[index]
        confidence = float(probabilities[index])
        return IntentPrompt(
            domain=domain,
            domain_confidence=domain_confidence,
            label=label,
            intent_family=_intent_family(label),
            confidence=confidence,
            purpose=PROMPTS[label],
            prompt=self._build_prompt(
                label,
                confidence,
                domain=domain,
                domain_confidence=domain_confidence,
                access_policy=access_policy,
                access_confidence=access_confidence,
            ),
            access_policy=access_policy,
            access_confidence=access_confidence,
        )

    @staticmethod
    def _build_prompt(
        label: str,
        confidence: float,
        *,
        domain: str = "gtnh",
        domain_confidence: float = 1.0,
        access_policy: str = "access_ae",
        access_confidence: float = 0.0,
    ) -> str:
        purpose = PROMPTS[label]
        reasoning_checks = REASONING_CHECKS.get(label, REASONING_CHECKS["casual"])
        return (
            "【小型 NLP 辅助提示（低权重，不是最终裁决）】\n"
            f"领域判断：{domain}（{domain_confidence:.3f}）\n"
            f"问题类型：{label}\n"
            f"分类置信度：{confidence:.3f}\n"
            f"AE 访问策略：{access_policy}（{access_confidence:.3f}）\n"
            f"用户目的：{purpose}\n"
            f"内部核查步骤：{reasoning_checks}\n"
            "该标签只作候选信号。若与完整句子的前提、约束、后续追问或"
            "检索证据冲突，必须服从完整句子和证据，不得按单个关键词回答。\n"
            "最终答案与问题的内部匹配置信度必须达到 0.80；明显不匹配时"
            "重新核对实体、目的和证据。\n"
            "按核查步骤选择证据，再直接回答。不要向用户输出分类标签、"
            "内部核查步骤或推理过程。"
        )

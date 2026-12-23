"""Learned embedding router using the already-loaded base model."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROUTE_PROTOTYPES: Mapping[str, Sequence[str]] = {
    "subjective": (
        "我现在的基地缺某种材料，接下来应该做什么",
        "结合当前库存和基地状态给出下一步建议",
        "我的机器或服务器现在有问题，应该怎么解决",
    ),
    "objective": (
        "某个物品需要什么配方，具体怎么做",
        "某个机器需要哪些结构方块或多少方块",
        "某个材料的来源和获得方式是什么",
        "某台机器的并行数量或电压要求是多少",
    ),
    "casual": (
        "你好，最近过得怎么样",
        "今天有点累，陪我聊聊天",
        "讲个笑话或者随便聊聊",
    ),
}

INTENT_PROTOTYPES: Mapping[str, Sequence[str]] = {
    "parallel": (
        "这台机器并行多少",
        "最大并行数量是多少",
        "满热后并行上限",
    ),
    "structure": (
        "这台机器要多少方块",
        "建造结构需要哪些方块",
        "全息投影的方块种类和数量",
    ),
    "voltage": (
        "这台机器要什么电压",
        "配方需要多少 EU/t",
        "能源仓最低电压等级",
    ),
    "recipe": (
        "这个物品怎么做",
        "合成配方和具体步骤",
        "材料在哪个机器里加工",
    ),
    "source": (
        "这个材料怎么来",
        "从哪获得这种资源",
        "矿石或原料来源",
    ),
    "mechanics": (
        "这台机器的机制是什么",
        "为什么它会停机或卡住",
        "超频和维护规则",
    ),
}

TASK_PROTOTYPES: Mapping[str, Sequence[str]] = {
    "mechanics": (
        "这台机器怎么工作，超频和并行是什么规则",
        "某个机器需要什么电压和结构方块",
        "机器为什么停机或者卡住",
    ),
    "recipe": (
        "这个物品怎么做",
        "某个材料从哪里获得",
        "这个配方的制作流程是什么",
    ),
    "inventory": (
        "家里有多少某种材料",
        "AE 里还有多少某种物品",
        "当前库存里的某种材料够不够",
    ),
    "planning": (
        "基地下一步应该做什么",
        "当前机器出问题应该怎么排查",
        "结合当前基地状态给出下一步规划",
    ),
    "mixed": (
        "制作某个物品还缺多少材料",
        "生产这个目标需要哪些原料，当前库存够不够",
        "合成这个物品还差什么",
    ),
    "casual": (
        "你好，今天过得怎么样",
        "陪我随便聊聊天",
        "讲个笑话吧",
    ),
}


class SemanticIntentRouter:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        head_path: str | Path | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.head_path = Path(head_path) if head_path else None
        self.route_classes: tuple[str, ...] = ()
        self.route_weights: torch.Tensor | None = None
        self.route_bias: torch.Tensor | None = None
        self.intent_classes: tuple[str, ...] = ()
        self.intent_weights: torch.Tensor | None = None
        self.intent_bias: torch.Tensor | None = None
        self.task_classes: tuple[str, ...] = ()
        self.task_weights: torch.Tensor | None = None
        self.task_bias: torch.Tensor | None = None
        self.route_vectors: dict[str, list[torch.Tensor]] = {}
        self.intent_vectors: dict[str, list[torch.Tensor]] = {}
        self.task_vectors: dict[str, list[torch.Tensor]] = {}
        if self.head_path and self.head_path.is_file():
            self._load_head(self.head_path)
        else:
            self.route_vectors = self._encode_prototypes(ROUTE_PROTOTYPES)
            self.intent_vectors = self._encode_prototypes(INTENT_PROTOTYPES)

    def _load_head(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as payload:
            self.route_classes = tuple(
                str(value) for value in payload["route_classes"].tolist()
            )
            self.route_weights = torch.from_numpy(
                payload["route_weights"].astype("float32", copy=True)
            ).to(self.device)
            self.route_bias = torch.from_numpy(
                payload["route_bias"].astype("float32", copy=True)
            ).to(self.device)
            self.intent_classes = tuple(
                str(value) for value in payload["intent_classes"].tolist()
            )
            self.intent_weights = torch.from_numpy(
                payload["intent_weights"].astype("float32", copy=True)
            ).to(self.device)
            self.intent_bias = torch.from_numpy(
                payload["intent_bias"].astype("float32", copy=True)
            ).to(self.device)
            if "task_weights" in payload:
                self.task_classes = tuple(
                    str(value) for value in payload["task_classes"].tolist()
                )
                self.task_weights = torch.from_numpy(
                    payload["task_weights"].astype("float32", copy=True)
                ).to(self.device)
                self.task_bias = torch.from_numpy(
                    payload["task_bias"].astype("float32", copy=True)
                ).to(self.device)
            else:
                self.task_vectors = self._encode_prototypes(TASK_PROTOTYPES)

    def _embed_many(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> torch.Tensor:
        vectors: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self.device)
            disable_adapter = getattr(self.model, "disable_adapter", None)
            adapter_context = (
                disable_adapter() if callable(disable_adapter) else nullcontext()
            )
            with adapter_context, torch.inference_mode():
                hidden = self.model(
                    **encoded,
                    output_hidden_states=True,
                ).hidden_states[-1]
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            batch_vectors = (hidden * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1)
            batch_vectors = batch_vectors / batch_vectors.norm(
                dim=-1,
                keepdim=True,
            ).clamp(min=1e-6)
            vectors.append(batch_vectors)
        if not vectors:
            return torch.empty((0, 0), device=self.device)
        return torch.cat(vectors, dim=0)

    def _embed(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)
        disable_adapter = getattr(self.model, "disable_adapter", None)
        adapter_context = (
            disable_adapter() if callable(disable_adapter) else nullcontext()
        )
        with adapter_context, torch.inference_mode():
            hidden = self.model(
                **encoded,
                output_hidden_states=True,
            ).hidden_states[-1]
        mask = encoded["attention_mask"][0].unsqueeze(-1).to(hidden.dtype)
        vector = (hidden[0] * mask).sum(dim=0) / mask.sum().clamp(min=1)
        return vector / vector.norm().clamp(min=1e-6)

    def _encode_prototypes(
        self,
        prototypes: Mapping[str, Sequence[str]],
    ) -> dict[str, list[torch.Tensor]]:
        return {
            label: [self._embed(text) for text in texts]
            for label, texts in prototypes.items()
        }

    @staticmethod
    def _best(
        vector: torch.Tensor,
        prototypes: Mapping[str, Sequence[torch.Tensor]],
    ) -> tuple[str, float]:
        scores = {
            label: max(float(vector @ item) for item in items)
            for label, items in prototypes.items()
        }
        label = max(scores, key=scores.get)
        return label, scores[label]

    @staticmethod
    def _linear(
        vector: torch.Tensor,
        weights: torch.Tensor,
        bias: torch.Tensor,
        classes: Sequence[str],
    ) -> tuple[str, float]:
        scores = weights @ vector.to(weights.dtype) + bias
        confidence, index = scores.softmax(dim=-1).max(dim=-1)
        return str(classes[int(index)]), float(confidence)

    def classify(self, text: str) -> dict[str, tuple[str, float]]:
        vector = self._embed(text)
        if (
            self.route_weights is not None
            and self.route_bias is not None
            and self.intent_weights is not None
            and self.intent_bias is not None
        ):
            route = self._linear(
                vector,
                self.route_weights,
                self.route_bias,
                self.route_classes,
            )
            intent = self._linear(
                vector,
                self.intent_weights,
                self.intent_bias,
                self.intent_classes,
            )
            if self.task_weights is not None and self.task_bias is not None:
                task = self._linear(
                    vector,
                    self.task_weights,
                    self.task_bias,
                    self.task_classes,
                )
            else:
                task = self._best(vector, self.task_vectors)
        else:
            route = self._best(vector, self.route_vectors)
            intent = self._best(vector, self.intent_vectors)
            task = self._best(vector, self.task_vectors)
        return {"route": route, "intent": intent, "task": task}

    def route(self, text: str) -> tuple[str, float]:
        return self.classify(text)["route"]

    def intent(self, text: str) -> tuple[str, float]:
        return self.classify(text)["intent"]

    def task(self, text: str) -> tuple[str, float]:
        return self.classify(text)["task"]

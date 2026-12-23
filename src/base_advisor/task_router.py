"""Refine semantic routes into an actionable GTNH task type."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class TaskRoute:
    task_type: str
    confidence: float
    requires_ae: bool
    requires_recipe: bool
    requires_knowledge: bool
    inventory_queries: tuple[str, ...]
    reason: str

    @property
    def intent_family(self) -> str:
        return {
            "inventory": "inventory_query",
            "planning": "base_advice",
            "mechanics": "knowledge_fact",
            "process": "knowledge_fact",
            "recipe": "knowledge_fact",
            "mixed": "mixed",
            "casual": "casual_chat",
        }.get(self.task_type, "casual_chat")

    @property
    def knowledge_subtype(self) -> str | None:
        if self.task_type in {"mechanics", "process", "recipe"}:
            return self.task_type
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.intent_family,
            "intent_family": self.intent_family,
            "task_type": self.task_type,
            "knowledge_subtype": self.knowledge_subtype,
            "confidence": self.confidence,
            "requires_ae": self.requires_ae,
            "requires_recipe": self.requires_recipe,
            "requires_knowledge": self.requires_knowledge,
            "inventory_queries": list(self.inventory_queries),
            "entities": list(self.inventory_queries),
            "needs": {
                "ae_inventory": self.requires_ae,
                "base_state": self.requires_ae,
                "knowledge_base": self.requires_knowledge,
                "recipe": self.requires_recipe,
            },
            "reason": self.reason,
        }


class TaskRouter:
    """Combine semantic classification with extracted slots.

    Semantic classification remains the primary signal. Slot extraction only
    distinguishes questions that the semantic route has already marked as
    GTNH-related.
    """

    _MIXED = re.compile(
        r"(?:做|制作|合成|生产|造).{0,24}"
        r"(?:缺|差|够不够|还差多少|需要多少|材料)",
        re.I,
    )

    def is_mixed_query(self, text: str) -> bool:
        return bool(self._MIXED.search(text))

    def route(
        self,
        text: str,
        semantic_route: Mapping[str, Any],
        inventory_queries: Sequence[str] = (),
        requirements: Sequence[Mapping[str, Any]] = (),
    ) -> TaskRoute:
        confidence = float(semantic_route.get("confidence", 0.5))
        question_type = str(semantic_route.get("question_type", "casual"))
        knowledge_intent = str(semantic_route.get("intent", ""))
        semantic_task = str(semantic_route.get("semantic_task", ""))
        semantic_task_confidence = float(
            semantic_route.get("semantic_task_confidence", confidence)
        )
        queries = tuple(str(item).strip() for item in inventory_queries if str(item).strip())

        route_evidence = {
            str(item)
            for item in semantic_route.get("route_evidence", [])
        }
        semantic_mixed_evidence = "live_context" in route_evidence
        if semantic_task == "mixed" and not (
            (self.is_mixed_query(text) and (queries or requirements))
            or semantic_mixed_evidence
        ):
            if question_type == "objective":
                semantic_task = (
                    "recipe"
                    if knowledge_intent in {"recipe", "source"}
                    else "mechanics"
                )
            else:
                semantic_task = "planning"

        if semantic_task in {
            "mechanics",
            "process",
            "recipe",
            "inventory",
            "planning",
            "mixed",
            "casual",
        }:
            task_confidence = min(confidence, semantic_task_confidence)
            return TaskRoute(
                task_type=semantic_task,
                confidence=task_confidence,
                requires_ae=semantic_task
                in {"inventory", "planning", "mixed"},
                requires_recipe=semantic_task in {"recipe", "mixed"},
                requires_knowledge=semantic_task
                in {"mechanics", "process", "recipe", "planning", "mixed"},
                inventory_queries=queries,
                reason="使用语义任务头判断问题需要的工具类型。",
            )

        if question_type == "casual":
            return TaskRoute(
                task_type="casual",
                confidence=confidence,
                requires_ae=False,
                requires_recipe=False,
                requires_knowledge=False,
                inventory_queries=(),
                reason="普通聊天，不读取基地状态。",
            )

        if question_type == "objective":
            if knowledge_intent in {"recipe", "source"}:
                return TaskRoute(
                    task_type="recipe",
                    confidence=confidence,
                    requires_ae=False,
                    requires_recipe=True,
                    requires_knowledge=True,
                    inventory_queries=(),
                    reason="客观配方或来源问题，只查版本化知识。",
                )
            return TaskRoute(
                task_type="mechanics",
                confidence=confidence,
                requires_ae=False,
                requires_recipe=False,
                requires_knowledge=True,
                inventory_queries=(),
                reason="客观机器机制、结构或参数问题。",
            )

        mixed = bool(self._MIXED.search(text)) and bool(
            queries or requirements
        )
        if mixed:
            return TaskRoute(
                task_type="mixed",
                confidence=confidence,
                requires_ae=True,
                requires_recipe=True,
                requires_knowledge=True,
                inventory_queries=queries,
                reason="问题同时依赖配方知识和当前库存。",
            )
        if queries:
            return TaskRoute(
                task_type="inventory",
                confidence=confidence,
                requires_ae=True,
                requires_recipe=False,
                requires_knowledge=False,
                inventory_queries=queries,
                reason="问题只查询当前库存数量。",
            )
        if requirements:
            return TaskRoute(
                task_type="mixed",
                confidence=confidence,
                requires_ae=True,
                requires_recipe=True,
                requires_knowledge=True,
                inventory_queries=(),
                reason="问题提供目标需求，需要库存与知识共同计算缺口。",
            )
        return TaskRoute(
            task_type="planning",
            confidence=confidence,
            requires_ae=True,
            requires_recipe=False,
            requires_knowledge=True,
            inventory_queries=(),
            reason="问题依赖当前基地状态并需要下一步规划。",
        )

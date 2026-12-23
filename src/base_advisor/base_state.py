"""Build a stable, evidence-oriented base snapshot from live observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class RequestContext:
    server_id: str = "local"
    group_id: str = "private"
    user_id: str = "local"
    base_id: str = "local:default"

    def as_dict(self) -> dict[str, str]:
        return {
            "server_id": self.server_id,
            "group_id": self.group_id,
            "user_id": self.user_id,
            "base_id": self.base_id,
        }


class BaseStateService:
    """Normalize services without promoting unknown fields to facts."""

    def build(
        self,
        observation: Mapping[str, Any],
        context: RequestContext,
    ) -> dict[str, Any]:
        services = observation.get("services", {})
        ae = services.get("ae_inventory", {})
        chat = services.get("chat_recognition", {})
        image = services.get("image_recognition", {})
        summary = ae.get("summary", {}) if isinstance(ae.get("summary"), Mapping) else {}
        counts = (
            summary.get("counts", {})
            if isinstance(summary.get("counts"), Mapping)
            else {}
        )
        advice = ae.get("advice", {}) if isinstance(ae.get("advice"), Mapping) else {}
        gaps = advice.get("advice", [])
        lookups = ae.get("inventory_lookups", [])
        knowledge = (
            observation.get("static_constraints", {})
            .get("knowledge_lookup", [])
        )

        ae_available = bool(ae.get("available"))
        knowledge_available = bool(knowledge)
        if ae_available and knowledge_available:
            sufficiency = "high"
        elif ae_available or knowledge_available:
            sufficiency = "medium"
        else:
            sufficiency = "low"

        missing_sources = []
        if ae.get("called") and not ae_available:
            missing_sources.append("ae_inventory")
        if chat.get("called") and not chat.get("available"):
            missing_sources.append("chat_recognition")
        if image.get("called") and not image.get("available"):
            missing_sources.append("image_recognition")
        missing_sources.extend(
            ["quest_progress", "server_metrics", "machine_metrics"]
        )

        return {
            "schema": "base_state.v1",
            "context": context.as_dict(),
            "gtnh_version": "2.9.x",
            "observed_at": observation.get("observed_at"),
            "progression": {
                "power_tier": "unknown",
                "chemistry_tier": "unknown",
                "space_tier": "unknown",
                "quest_chapter": "unknown",
            },
            "power": {
                "generation_eu_t": None,
                "consumption_eu_t": None,
                "buffer": None,
                "brownout_risk": "unknown",
            },
            "machines": [],
            "ae": {
                "called": bool(ae.get("called")),
                "available": ae_available,
                "refreshed": bool(ae.get("refreshed")),
                "as_of": ae.get("as_of"),
                "counts": dict(counts),
                "gaps": list(gaps) if isinstance(gaps, list) else [],
                "inventory_lookups": (
                    list(lookups) if isinstance(lookups, list) else []
                ),
                "crafting_capacity": (
                    advice.get("crafting_capacity")
                    if isinstance(advice, Mapping)
                    else None
                ),
            },
            "knowledge": {
                "available": knowledge_available,
                "items": list(knowledge) if isinstance(knowledge, list) else [],
            },
            "perception": {
                "chat_label": chat.get("label"),
                "chat_available": bool(chat.get("available")),
                "image_label": image.get("label"),
                "image_available": bool(image.get("available")),
            },
            "source_freshness": {
                "ae_inventory": ae.get("as_of"),
                "chat_recognition": "current_turn" if chat.get("called") else None,
                "image_recognition": "current_turn" if image.get("called") else None,
                "quest_progress": None,
                "server_metrics": None,
                "machine_metrics": None,
            },
            "missing_sources": missing_sources,
            "data_sufficiency": sufficiency,
            "confidence": {
                "overall": sufficiency,
                "inventory": "high" if ae_available else "unknown",
                "progression": "unknown",
                "power": "unknown",
                "machines": "unknown",
            },
            "do_not_infer_unobserved_machine_state": True,
        }

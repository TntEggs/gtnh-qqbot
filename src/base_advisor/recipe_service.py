"""Entity and recipe-oriented access to curated GTNH knowledge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.base_advisor.wiki_snapshot import WikiSnapshotStore


@dataclass(frozen=True)
class RecipeLookup:
    query: str
    status: str
    title: str
    answer: str
    sources: tuple[str, ...]
    confidence: str
    structured: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "title": self.title,
            "answer": self.answer,
            "sources": list(self.sources),
            "confidence": self.confidence,
            "structured": self.structured,
        }


class RecipeService:
    def __init__(
        self,
        facts: Sequence[Mapping[str, Any]],
        wiki_snapshot: WikiSnapshotStore | None,
    ) -> None:
        self.facts = list(facts)
        self.wiki_snapshot = wiki_snapshot

    def resolve_entity(self, query: str) -> dict[str, Any]:
        normalized = query.casefold()
        for fact in self.facts:
            names = [str(name) for name in fact.get("names", [])]
            for name in names:
                if name.casefold() in normalized:
                    return {
                        "status": "matched",
                        "canonical_name": name,
                        "entity_id": fact.get("id"),
                        "aliases": names,
                        "source": fact.get("source"),
                    }
        if self.wiki_snapshot is not None:
            hits = self.wiki_snapshot.search(query, limit=1)
            if hits:
                hit = hits[0]
                return {
                    "status": "matched",
                    "canonical_name": hit.title,
                    "entity_id": None,
                    "aliases": [hit.title],
                    "source": hit.url,
                }
        return {
            "status": "missing",
            "canonical_name": None,
            "entity_id": None,
            "aliases": [],
            "source": None,
        }

    def lookup(self, query: str) -> RecipeLookup:
        entity = self.resolve_entity(query)
        for fact in self.facts:
            if fact.get("id") == entity.get("entity_id"):
                return RecipeLookup(
                    query=query,
                    status="matched",
                    title=str(fact.get("id", "quick_fact")),
                    answer=str(fact.get("answer", "")),
                    sources=(str(fact.get("source", "quick_fact")),),
                    confidence="high",
                    structured={
                        "answers": fact.get("answers", {}),
                        "topics": fact.get("topics", []),
                    },
                )
        if self.wiki_snapshot is not None:
            hits = self.wiki_snapshot.search(query, limit=1)
            if hits:
                hit = hits[0]
                return RecipeLookup(
                    query=query,
                    status="matched",
                    title=hit.title,
                    answer=hit.text,
                    sources=(hit.url, hit.source),
                    confidence="medium",
                    structured={
                        "updated": hit.updated,
                        "score": hit.score,
                    },
                )
        return RecipeLookup(
            query=query,
            status="missing",
            title="",
            answer="",
            sources=(),
            confidence="unknown",
            structured={},
        )

    def expand_requirements(
        self,
        query: str,
        quantity: int,
    ) -> dict[str, Any]:
        lookup = self.lookup(query)
        return {
            "status": "unavailable",
            "query": query,
            "quantity": quantity,
            "reason": (
                "当前本地知识没有结构化配方数量图；请以 NEI 或结构化配方库为准。"
            ),
            "evidence": list(lookup.sources),
        }

"""Single-model GTNH advisor package."""

from __future__ import annotations

from typing import Any

__all__ = ["UnifiedGTNHAdvisor"]


def __getattr__(name: str) -> Any:
    if name == "UnifiedGTNHAdvisor":
        from .unified_runtime import UnifiedGTNHAdvisor

        return UnifiedGTNHAdvisor
    raise AttributeError(name)

"""Cross-language entity hints from the local GTNH localization files."""

from __future__ import annotations

import json
import re
from pathlib import Path

_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_.+-]{2,}")


class LocalizationGlossary:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.records: list[dict[str, str]] = []
        if self.path and self.path.is_file():
            self.records = [
                json.loads(line)
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        self._zh = [
            (str(item["zh"]).casefold(), str(item["en"]))
            for item in self.records
            if len(str(item.get("zh", "")).strip()) >= 2
        ]
        self._en = [
            (str(item["en"]).casefold(), str(item["zh"]))
            for item in self.records
            if len(str(item.get("en", "")).strip()) >= 3
        ]
        acronyms = []
        for en, zh in self._en:
            words = re.findall(r"[A-Za-z0-9]+", en)
            if len(words) >= 2:
                acronym = "".join(word[0] for word in words).casefold()
                if len(acronym) >= 2:
                    acronyms.append((acronym, zh))
        self._en.extend(acronyms)
        self._zh.sort(key=lambda item: len(item[0]), reverse=True)
        self._en.sort(key=lambda item: len(item[0]), reverse=True)

    @staticmethod
    def _compact(value: str) -> str:
        return _SPACE.sub("", value).casefold()

    def expand(self, query: str, limit: int = 6) -> list[str]:
        compact = self._compact(query)
        results: list[str] = []

        def add(value: str) -> None:
            value = value.strip()
            if value and value.casefold() != query.casefold() and value not in results:
                results.append(value)

        for zh, en in self._zh:
            if zh and (zh in compact or (len(compact) >= 2 and compact in zh)):
                add(en)
                if len(results) >= limit:
                    return results
        for word in _WORD.findall(query):
            folded = word.casefold()
            for en, zh in self._en:
                if en == folded:
                    add(zh)
                    if len(results) >= limit:
                        return results
        return results

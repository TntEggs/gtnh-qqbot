from __future__ import annotations

import json
from pathlib import Path

from src.base_advisor.wiki import WikiLearningClient


def test_wiki_lookup_and_append_only_learning(tmp_path: Path) -> None:
    payload = {
        "query": {
            "pages": {
                "1": {
                    "title": "Example GTNH Machine",
                    "extract": "The machine requires EV power and four casings.",
                }
            }
        }
    }
    learned = tmp_path / "wiki_learned.md"
    client = WikiLearningClient(
        learned_path=learned,
        transport=lambda _url, _timeout: json.dumps(payload),
    )
    evidence, error = client.search("Example GTNH Machine")

    assert error is None
    assert evidence is not None
    assert evidence.title == "Example GTNH Machine"
    assert client.learn(evidence) is True
    assert client.learn(evidence) is False
    text = learned.read_text(encoding="utf-8")
    assert text.count("## Example GTNH Machine") == 1
    assert "The machine requires EV power" in text

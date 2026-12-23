"""Tests for the open-weights attribution builder."""

from __future__ import annotations

import csv
import json
import sys

from scripts import build_weights_attribution as attribution


def _write_jsonl(path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_attribution_keeps_metadata_and_drops_body(tmp_path) -> None:
    en_snapshot = tmp_path / "en.jsonl"
    zh_snapshot = tmp_path / "zh.jsonl"
    output_dir = tmp_path / "attribution"

    _write_jsonl(
        en_snapshot,
        [
            {
                "pageid": 1,
                "title": "EBF",
                "url": "https://example.test/en/EBF",
                "updated": "2026-12-03T00:00:00Z",
                "text": "ENGLISH BODY MUST NOT BE COPIED",
                "wikitext": "{{English body}}",
            }
        ],
    )
    _write_jsonl(
        zh_snapshot,
        [
            {
                "pageid": 2,
                "title": "工业高炉",
                "url": "https://example.test/zh/工业高炉",
                "updated": "2026-12-03T00:00:00Z",
                "text": "中文正文不得复制",
                "wikitext": "{{中文正文}}",
            }
        ],
    )

    argv = [
        "build_weights_attribution.py",
        "--en-snapshot",
        str(en_snapshot),
        "--zh-snapshot",
        str(zh_snapshot),
        "--output-dir",
        str(output_dir),
    ]
    original_argv = sys.argv
    sys.argv = argv
    try:
        assert attribution.main() == 0
    finally:
        sys.argv = original_argv

    with (output_dir / "pages.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 2
    assert [row["language"] for row in rows] == ["en", "zh"]
    assert rows[0]["license"] == "CC BY-SA 4.0"
    assert rows[1]["license"] == "CC BY-NC-SA 3.0"
    assert rows[0]["source"] == "数据来源GTNH中文与英文wiki"
    assert rows[1]["source"] == "数据来源GTNH中文与英文wiki"
    assert rows[0]["url"] == "https://example.test/en/EBF"
    assert rows[1]["title"] == "工业高炉"

    copied = (output_dir / "pages.csv").read_text(encoding="utf-8")
    copied += (output_dir / "pages.jsonl").read_text(encoding="utf-8")
    assert "ENGLISH BODY" not in copied
    assert "中文正文" not in copied
    assert str(tmp_path) not in copied

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["pages_total"] == 2
    assert summary["pages_by_language"] == {"en": 1, "zh": 1}
    assert summary["outputs"]["pages_csv"]["sha256"]

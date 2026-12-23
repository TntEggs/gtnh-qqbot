#!/usr/bin/env python3
"""Build a per-page attribution list for an open-weights release.

The release does not redistribute Wiki text.  CC BY-SA and CC BY-NC-SA still
require attribution, a license notice, a link to the source, and an
indication of modifications.  This script turns the local snapshots into a
machine-readable attribution file (CSV + JSONL) that can ship next to the
weights.

Usage:

    python scripts/build_weights_attribution.py `
        --en-snapshot knowledge/wiki_snapshot.jsonl `
        --zh-snapshot knowledge/wiki_zh_snapshot.jsonl `
        --output-dir dist/gtnh_unified_1p5b_v1_open_weights/attribution
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

EN_LICENSE = "CC BY-SA 4.0"
ZH_LICENSE = "CC BY-NC-SA 3.0"
SOURCE_LABEL = "数据来源GTNH中文与英文wiki"
EN_NOTE = "CC BY-SA 4.0；页面版权页另有说明的以页面为准。"
ZH_NOTE = (
    "中文原创与 MCMOD 衍生内容默认 CC BY-NC-SA 3.0；"
    "中译自英文的页面可能为 CC BY-SA 3.0。以页面版权页为准。"
)

FIELDS = [
    "language",
    "pageid",
    "title",
    "url",
    "updated",
    "license",
    "license_note",
    "source",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pages(path: Path, language: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                page = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            rows.append(
                {
                    "language": language,
                    "pageid": str(page.get("pageid", "")),
                    "title": str(page.get("title") or "").strip(),
                    "url": str(page.get("url") or "").strip(),
                    "updated": str(page.get("updated", "")),
                    "license": EN_LICENSE if language == "en" else ZH_LICENSE,
                    "license_note": EN_NOTE if language == "en" else ZH_NOTE,
                    "source": SOURCE_LABEL,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--en-snapshot", required=True, type=Path)
    parser.add_argument("--zh-snapshot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_pages(args.en_snapshot, "en") + read_pages(args.zh_snapshot, "zh")
    rows.sort(key=lambda row: (row["language"], row["title"], row["pageid"]))

    csv_path = output_dir / "pages.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = output_dir / "pages.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "schema": "gtnh_weights_attribution.v1",
        "pages_total": len(rows),
        "pages_by_language": {
            "en": sum(1 for row in rows if row["language"] == "en"),
            "zh": sum(1 for row in rows if row["language"] == "zh"),
        },
        "license_by_language": {
            "en": EN_LICENSE,
            "zh": ZH_LICENSE,
        },
        "source": SOURCE_LABEL,
        "snapshots": {
            "en": {
                "sha256": sha256_file(args.en_snapshot),
            },
            "zh": {
                "sha256": sha256_file(args.zh_snapshot),
            },
        },
        "outputs": {
            "pages_csv": {
                "path": csv_path.name,
                "bytes": csv_path.stat().st_size,
                "sha256": sha256_file(csv_path),
            },
            "pages_jsonl": {
                "path": jsonl_path.name,
                "bytes": jsonl_path.stat().st_size,
                "sha256": sha256_file(jsonl_path),
            },
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} pages to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

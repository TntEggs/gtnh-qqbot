"""Convert browser-exported GTNH Wiki API batches into a local search corpus."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REF = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>", re.S)
_WIKI_LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_HEADING = re.compile(r"^\s*={2,6}\s*(.*?)\s*={2,6}\s*$", re.M)
_TEMPLATE = re.compile(r"\{\{|\}\}")
_TABLE_LINE = re.compile(r"^\s*(?:\{\||\|\}|\|-|\||!)\s*", re.M)
_SPACE = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_wikitext(value: str, title: str) -> str:
    text = _COMMENT.sub("", value)
    text = re.sub(r"\{\{\s*SUBPAGENAME\s*\}\}", title, text, flags=re.I)
    text = _REF.sub("", text)
    text = re.sub(
        r"\[\[(?:File|Image|Category):[^\]]*\]\]",
        "",
        text,
        flags=re.I,
    )
    text = _WIKI_LINK.sub(
        lambda match: (match.group(2) or match.group(1)).strip(),
        text,
    )
    text = _HEADING.sub(lambda match: "\n" + match.group(1).strip() + "\n", text)
    text = _TABLE_LINE.sub("\n", text)
    text = _TEMPLATE.sub("\n", text)
    text = text.replace("|", " ").replace("'''", "").replace("''", "")
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = _SPACE.sub(" ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def iter_pages(batch_dir: Path):
    for path in sorted(batch_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        pages = payload.get("query", {}).get("pages", [])
        if isinstance(pages, list):
            yield from pages
        elif isinstance(pages, dict):
            yield from pages.values()


def page_record(
    page: dict[str, Any],
    page_url_prefix: str,
) -> dict[str, Any] | None:
    title = str(page.get("title", "")).strip()
    if not title or int(page.get("ns", 0)) != 0:
        return None
    revisions = page.get("revisions") or []
    if not revisions:
        return None
    revision = revisions[-1]
    slot = revision.get("slots", {}).get("main", {})
    raw = slot.get("content")
    if not isinstance(raw, str):
        return None
    cleaned = clean_wikitext(raw, title)
    if len(cleaned) < 20:
        return None
    return {
        "pageid": int(page.get("pageid", 0)),
        "title": title,
        "url": page_url_prefix
        + title.replace(" ", "_").replace("/", "%2F"),
        "updated": revision.get("timestamp"),
        "text": cleaned,
        "wikitext": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=ROOT / ".cache" / "wiki_snapshot_batches",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "knowledge" / "wiki_snapshot.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "knowledge" / "wiki_snapshot_manifest.json",
    )
    parser.add_argument(
        "--source-url",
        default="https://wiki.gtnewhorizons.com/w/api.php",
    )
    parser.add_argument(
        "--page-url-prefix",
        default="https://wiki.gtnewhorizons.com/wiki/",
    )
    parser.add_argument(
        "--source-method",
        default="validated_browser_session",
    )
    args = parser.parse_args()

    records: dict[str, dict[str, Any]] = {}
    duplicate_pages = 0
    for page in iter_pages(args.batch_dir):
        record = page_record(page, args.page_url_prefix)
        if record is None:
            continue
        key = f"{record['pageid']}\0{record['title']}"
        if key in records:
            duplicate_pages += 1
            continue
        records[key] = record

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in sorted(records.values(), key=lambda item: item["title"].casefold()):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest = {
        "schema": "gtnh_wiki_snapshot.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": args.source_url,
        "source_method": args.source_method,
        "batch_dir": str(args.batch_dir),
        "unique_pages": len(records),
        "duplicate_pages_skipped": duplicate_pages,
        "bytes": args.output.stat().st_size,
        "sha256": digest,
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

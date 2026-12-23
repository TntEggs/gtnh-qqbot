"""Build a bilingual block-name index from GTNH localization files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

_NORMALIZE = re.compile(r"\s+")
_CONTROL = re.compile(r"(?:%[0-9$]*[sdif]|[{}#=<>])", re.I)


def _clean_name(value: str) -> str:
    value = value.strip().strip("\"'“”")
    return _NORMALIZE.sub(" ", value).strip()


def _normalized(value: str) -> str:
    return _NORMALIZE.sub("", value).casefold()


def _has_cjk(value: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", value))


def _is_block_name(record: dict[str, Any]) -> bool:
    key = str(record.get("key", "")).casefold()
    en = _clean_name(str(record.get("en", "")))
    zh = _clean_name(str(record.get("zh", "")))
    if not key.endswith(".name") or not en or not zh:
        return False
    if key.startswith(("item.", "gt.metaitem.", "gt.metatool.")):
        return False
    if _CONTROL.search(en) or _CONTROL.search(zh):
        return False
    if len(en) > 160 or len(zh) > 160:
        return False
    return (
        key.startswith("tile.")
        or key.startswith("block.")
        or "block" in key
        or "machine" in key
        or "hatch" in key
        or "bus" in key
    )


def _kind(key: str) -> str:
    lower = key.casefold()
    if "hatch" in lower or "bus" in lower:
        return "functional_block"
    if "machine" in lower or "blockmachines" in lower:
        return "machine"
    if "casing" in lower:
        return "casing"
    if "frame" in lower:
        return "frame"
    return "block"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _wiki_alias_map(path: Path) -> dict[str, list[dict[str, str]]]:
    mapping: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    if not path.is_file():
        return {}
    for row in _load_jsonl(path):
        normalized = str(row.get("normalized", ""))
        entity_id = str(row.get("entity_id", ""))
        title = str(row.get("target_title", ""))
        if not normalized or not entity_id or not title:
            continue
        mapping[normalized][entity_id] = {
            "entity_id": entity_id,
            "title": title,
            "language": str(row.get("language", "")),
        }
    return {
        key: sorted(values.values(), key=lambda item: item["title"].casefold())
        for key, values in mapping.items()
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "block_id",
        "kind",
        "en_name",
        "zh_name",
        "wiki_matches",
        "source",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "wiki_matches": " | ".join(
                        match["title"] for match in row["wiki_matches"]
                    ),
                }
            )


def build_block_index(
    localization_path: Path,
    wiki_aliases_path: Path,
    wiki_multiblocks_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    localization = _load_jsonl(localization_path)
    wiki = _wiki_alias_map(wiki_aliases_path)
    blocks: list[dict[str, Any]] = []
    alias_rows: list[dict[str, Any]] = []
    for raw in localization:
        if not _is_block_name(raw):
            continue
        key = str(raw["key"]).strip()
        block_id = key[: -len(".name")]
        en = _clean_name(str(raw["en"]))
        zh = _clean_name(str(raw["zh"]))
        kind = _kind(key)
        matches: dict[str, dict[str, str]] = {}
        for value in (en, zh):
            for match in wiki.get(_normalized(value), []):
                matches[match["entity_id"]] = match
        row = {
            "block_id": block_id,
            "kind": kind,
            "en_name": en,
            "zh_name": zh,
            "source": str(raw.get("source", "")),
            "wiki_matches": sorted(
                matches.values(), key=lambda item: item["title"].casefold()
            ),
        }
        blocks.append(row)
        for alias, language, alias_type in (
            (en, "en", "english_name"),
            (zh, "zh", "chinese_name"),
        ):
            alias_rows.append(
                {
                    "alias": alias,
                    "normalized": _normalized(alias),
                    "language": language,
                    "alias_type": alias_type,
                    "block_id": block_id,
                    "kind": kind,
                    "target_en": en,
                    "target_zh": zh,
                    "source": str(raw.get("source", "")),
                }
            )

    existing = {
        _normalized(item[field])
        for item in blocks
        for field in ("en_name", "zh_name")
        if item[field]
    }
    wiki_component_count = 0
    if wiki_multiblocks_path and wiki_multiblocks_path.is_file():
        for page in _load_jsonl(wiki_multiblocks_path):
            for component in page.get("components", []):
                for name in component.get("item_names", []):
                    name = _clean_name(str(name))
                    normalized = _normalized(name)
                    if (
                        not name
                        or not normalized
                        or normalized in existing
                        or name.startswith("@")
                        or "{{" in name
                    ):
                        continue
                    language = "zh" if _has_cjk(name) else "en"
                    en_name = name if language == "en" else ""
                    zh_name = name if language == "zh" else ""
                    kind = (
                        "functional_block"
                        if component.get("functional")
                        else "frame"
                        if "框架" in name or "frame" in name.casefold()
                        else "casing"
                    )
                    block_id = "wiki-component:" + hashlib.sha256(
                        name.encode("utf-8")
                    ).hexdigest()[:20]
                    matches = wiki.get(normalized, [])
                    blocks.append(
                        {
                            "block_id": block_id,
                            "kind": kind,
                            "en_name": en_name,
                            "zh_name": zh_name,
                            "source": (
                                f"{wiki_multiblocks_path.as_posix()}:"
                                f"{page.get('title', '')}"
                            ),
                            "wiki_matches": matches,
                        }
                    )
                    alias_rows.append(
                        {
                            "alias": name,
                            "normalized": normalized,
                            "language": language,
                            "alias_type": (
                                "chinese_component_name"
                                if language == "zh"
                                else "english_component_name"
                            ),
                            "block_id": block_id,
                            "kind": kind,
                            "target_en": en_name,
                            "target_zh": zh_name,
                            "source": (
                                f"{wiki_multiblocks_path.as_posix()}:"
                                f"{page.get('title', '')}"
                            ),
                        }
                    )
                    existing.add(normalized)
                    wiki_component_count += 1

    blocks.sort(key=lambda item: (item["zh_name"].casefold(), item["en_name"].casefold()))
    alias_rows.sort(
        key=lambda item: (
            item["normalized"],
            item["block_id"],
        )
    )
    summary = {
        "blocks": len(blocks),
        "alias_rows": len(alias_rows),
        "kinds": dict(sorted(Counter(item["kind"] for item in blocks).items())),
        "unique_chinese_names": len({item["zh_name"] for item in blocks}),
        "unique_english_names": len(
            {item["en_name"].casefold() for item in blocks}
        ),
        "wiki_linked_blocks": sum(bool(item["wiki_matches"]) for item in blocks),
        "wiki_component_only_blocks": wiki_component_count,
        "source_records": len(localization),
        "source_localization": localization_path.as_posix(),
        "wiki_alias_index": wiki_aliases_path.as_posix(),
        "wiki_multiblock_index": (
            wiki_multiblocks_path.as_posix() if wiki_multiblocks_path else None
        ),
        "notice": (
            "Names originate from the local GTNH 2.9.0b2 game installation, "
            "included mod resource packs, and GTNH Wiki structure tables. "
            "Follow the corresponding pack, mod, and Wiki licenses; this index "
            "does not grant rights to redistribute source assets."
        ),
    }
    return blocks, alias_rows, summary


def write_outputs(
    blocks: list[dict[str, Any]],
    alias_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    paths = {
        "blocks": output_dir / "gtnh_block_dictionary.jsonl",
        "aliases": output_dir / "gtnh_block_aliases.jsonl",
        "csv": output_dir / "gtnh_block_dictionary.csv",
        "manifest": output_dir / "gtnh_block_dictionary_manifest.json",
    }
    _write_jsonl(paths["blocks"], blocks)
    _write_jsonl(paths["aliases"], alias_rows)
    _write_csv(paths["csv"], blocks)
    manifest = {
        "schema": "gtnh_block_dictionary.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **summary,
        "outputs": {},
    }
    for name, path in paths.items():
        if name == "manifest" or not path.exists():
            continue
        manifest["outputs"][name] = {
            "path": path.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--localization",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_localization.jsonl",
    )
    parser.add_argument(
        "--wiki-aliases",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_wiki_aliases.jsonl",
    )
    parser.add_argument(
        "--wiki-multiblocks",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_wiki_multiblocks.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "knowledge",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    blocks, aliases, summary = build_block_index(
        args.localization,
        args.wiki_aliases,
        args.wiki_multiblocks,
    )
    manifest = write_outputs(blocks, aliases, summary, args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

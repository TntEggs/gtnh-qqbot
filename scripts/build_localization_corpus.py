"""Build a bilingual GTNH localization index from a game installation or pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_LANG_LINE = re.compile(r"^\s*(?:[A-Za-z]:)?([^=\s][^=]*)=(.*)$")
_CHINESE = re.compile(r"[\u4e00-\u9fff]")
_FORMAT = re.compile(r"§[0-9A-FK-OR]", re.I)


def clean_value(value: str) -> str:
    return _FORMAT.sub("", value).replace("\\n", " ").strip()


def parse_lang(data: bytes) -> dict[str, str]:
    text = data.decode("utf-8-sig", errors="replace")
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = _LANG_LINE.match(line)
        if not match:
            continue
        key = match.group(1).strip()
        value = clean_value(match.group(2))
        if key and value:
            values[key] = value
    return values


def add_pair(
    records: dict[tuple[str, str], dict[str, Any]],
    *,
    key: str,
    en: str,
    zh: str,
    source: str,
) -> None:
    en = clean_value(en)
    zh = clean_value(zh)
    if not en or not zh or not _CHINESE.search(zh):
        return
    if len(en) > 240 or len(zh) > 240:
        return
    identity = (en.casefold(), zh)
    records.setdefault(
        identity,
        {
            "key": key,
            "en": en,
            "zh": zh,
            "source": source,
        },
    )


def collect_loose_lang(game_dir: Path, records: dict[tuple[str, str], dict[str, Any]]) -> int:
    grouped: dict[str, dict[str, Path]] = {}
    for path in game_dir.rglob("*.lang"):
        stem = path.stem
        if stem.endswith("_zh_CN"):
            normalized_locale = "zh_CN"
        elif stem.endswith("_en_US") or stem.endswith("_US"):
            normalized_locale = "en_US"
        else:
            continue
        grouped.setdefault(path.parent.as_posix(), {})[normalized_locale] = path
    count = 0
    for paths in grouped.values():
        if "zh_CN" not in paths or "en_US" not in paths:
            continue
        zh_values = parse_lang(paths["zh_CN"].read_bytes())
        en_values = parse_lang(paths["en_US"].read_bytes())
        for key, zh in zh_values.items():
            en = en_values.get(key)
            if en:
                before = len(records)
                add_pair(
                    records,
                    key=key,
                    en=en,
                    zh=zh,
                    source=paths["zh_CN"].as_posix(),
                )
                count += len(records) > before
    return count


def collect_jars(game_dir: Path, records: dict[tuple[str, str], dict[str, Any]]) -> int:
    mods_dir = game_dir / "mods"
    if not mods_dir.is_dir():
        return 0
    count = 0
    for jar_path in sorted(mods_dir.glob("*.jar")):
        try:
            with zipfile.ZipFile(jar_path) as archive:
                entries = {
                    name: name
                    for name in archive.namelist()
                    if name.endswith((".lang", ".json"))
                }
                for name in list(entries):
                    if not name.endswith("zh_CN.lang"):
                        continue
                    prefix = name[: -len("zh_CN.lang")]
                    en_name = next(
                        (
                            candidate
                            for candidate in (
                                prefix + "en_US.lang",
                                prefix + "en_US.lang",
                                prefix + "en_US.lang",
                                prefix + "en_US.lang",
                            )
                            if candidate in entries
                        ),
                        None,
                    )
                    if en_name is None:
                        continue
                    zh_values = parse_lang(archive.read(name))
                    en_values = parse_lang(archive.read(en_name))
                    for key, zh in zh_values.items():
                        en = en_values.get(key)
                        if en:
                            before = len(records)
                            add_pair(
                                records,
                                key=key,
                                en=en,
                                zh=zh,
                                source=f"{jar_path.name}:{name}",
                            )
                            count += len(records) > before
        except (OSError, zipfile.BadZipFile):
            continue
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_localization.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "knowledge" / "gtnh_localization_manifest.json",
    )
    parser.add_argument(
        "--bandizip",
        type=Path,
        default=Path(r"D:\Bandizip\bz.exe"),
    )
    args = parser.parse_args()

    records: dict[tuple[str, str], dict[str, Any]] = {}
    temp_dir = None
    game_dir = args.game_dir
    if args.archive and args.archive.is_file() and args.bandizip.is_file():
        temp_dir = Path(tempfile.mkdtemp(prefix="gtnh-localization-", dir=ROOT / ".cache"))
        result = subprocess.run(
            [str(args.bandizip), "x", "-y", f"-o:{temp_dir}", str(args.archive)],
            check=False,
            capture_output=True,
        )
        if result.returncode == 0:
            game_dir = temp_dir
    try:
        loose_pairs = collect_loose_lang(game_dir, records)
        jar_pairs = collect_jars(game_dir, records)
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in sorted(
            records.values(),
            key=lambda item: (item["zh"].casefold(), item["en"].casefold()),
        ):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest = {
        "schema": "gtnh_localization.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_dir": str(game_dir),
        "archive": str(args.archive) if args.archive else None,
        "loose_pairs_added": loose_pairs,
        "jar_pairs_added": jar_pairs,
        "unique_pairs": len(records),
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

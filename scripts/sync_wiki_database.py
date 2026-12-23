"""Rebuild structured Wiki tables from snapshots and optionally apply changes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = (
    "gtnh_wiki_entities.jsonl",
    "gtnh_wiki_multiblocks.jsonl",
    "gtnh_wiki_aliases.jsonl",
    "gtnh_wiki_multiblocks.csv",
    "gtnh_wiki_aliases.csv",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_sha256(path: Path) -> str:
    if path.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        canonical = "\n".join(
            sorted(
                json.dumps(row, ensure_ascii=False, sort_keys=True)
                for row in rows
            )
        )
    elif path.suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        canonical = "\n".join(
            sorted(
                json.dumps(row, ensure_ascii=False, sort_keys=True)
                for row in rows
            )
        )
    else:
        return sha256(path)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_builder(output_dir: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "extract_wiki_catalog.py"),
            "--snapshots",
            str(ROOT / "knowledge" / "wiki_zh_snapshot.jsonl"),
            str(ROOT / "knowledge" / "wiki_snapshot.jsonl"),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    knowledge = ROOT / "knowledge"
    with tempfile.TemporaryDirectory(
        prefix="wiki_db_compare_",
        dir=ROOT / ".cache",
    ) as temporary:
        candidate = Path(temporary)
        run_builder(candidate)
        differences = []
        for name in GENERATED_FILES:
            current = knowledge / name
            generated = candidate / name
            if not generated.is_file():
                differences.append({"file": name, "status": "missing_candidate"})
            elif not current.is_file():
                differences.append({"file": name, "status": "missing_current"})
            elif semantic_sha256(current) != semantic_sha256(generated):
                differences.append(
                    {
                        "file": name,
                        "status": "changed",
                        "current_semantic_sha256": semantic_sha256(current),
                        "candidate_semantic_sha256": semantic_sha256(generated),
                    }
                )

        if not differences:
            print("Wikipedia snapshots and structured database are synchronized.")
            return 0

        print("Structured database differences detected:")
        for item in differences:
            print(item)
        if not args.apply:
            print("Run again with --apply to back up and replace generated tables.")
            return 2

        backup = ROOT / ".cache" / (
            "wiki_db_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        backup.mkdir(parents=True)
        for name in GENERATED_FILES:
            current = knowledge / name
            if current.is_file():
                shutil.copy2(current, backup / name)
        run_builder(knowledge)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "extract_localization_blocks.py")],
            cwd=ROOT,
            check=True,
        )
        print(f"Replaced generated Wiki tables. Backup: {backup}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Filter the dual-task dataset down to GTNH objective knowledge only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "base_situation_lora"
DEFAULT_OUTPUT = ROOT / "datasets" / "gtnh_knowledge_lora"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split in ("train", "validation", "test"):
        rows = []
        with (args.source / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("question_type") == "objective" or row.get("kind") in {
                    "static_knowledge",
                    "objective_knowledge",
                }:
                    rows.append(row)
        with (args.outdir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        counts[split] = len(rows)

    manifest = {
        "name": "gtnh_knowledge_lora",
        "source": str(args.source),
        "purpose": "GTNH objective knowledge only; never trains normal conversation or live-base diagnosis behavior.",
        "splits": counts,
    }
    (args.outdir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

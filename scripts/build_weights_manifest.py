#!/usr/bin/env python3
"""Build manifest.json for a GTNH open-weights release folder.

The manifest records the base model, adapter identity, weight license,
training-data provenance, training hyperparameters and a SHA-256 for every
file in the release folder.  It deliberately contains no Wiki text.

Usage:

    python scripts/build_weights_manifest.py `
        --release-dir dist/gtnh_unified_1p5b_v1_open_weights
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(release: Path, name: str, created_at: str) -> dict:
    adapter_dir = release / "adapters" / "gtnh"
    adapter_path = adapter_dir / "adapter_model.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    metrics_path = adapter_dir / "training_metrics.json"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    attribution_summary = json.loads(
        (release / "attribution" / "summary.json").read_text(encoding="utf-8")
    )

    with (release / "attribution" / "pages.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        pages = list(csv.DictReader(fh))
    en_pages = sum(1 for row in pages if row["language"] == "en")
    zh_pages = sum(1 for row in pages if row["language"] == "zh")

    files = []
    for path in sorted(release.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files.append(
            {
                "path": path.relative_to(release).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    snapshots = attribution_summary["snapshots"]
    return {
        "schema": "gtnh_open_weights_release.v1",
        "name": name,
        "created_at": created_at,
        "base_model": {
            "id": "Qwen/Qwen2.5-1.5B-Instruct",
            "license": "Apache-2.0",
            "redistributed": False,
        },
        "adapter": {
            "path": "adapters/gtnh",
            "format": "peft-lora",
            "bytes": adapter_path.stat().st_size,
            "sha256": sha256_file(adapter_path),
            "config_sha256": sha256_file(config_path),
            "rank": config.get("r"),
            "alpha": config.get("lora_alpha"),
            "dropout": config.get("lora_dropout"),
            "target_modules": config.get("target_modules", []),
        },
        "weights_license": {
            "id": "CC-BY-NC-SA-4.0",
            "name": (
                "Creative Commons Attribution-NonCommercial-ShareAlike "
                "4.0 International"
            ),
            "url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            "commercial_use": False,
            "share_alike": True,
            "attribution_required": True,
            "source_license_note": (
                "English Wiki source pages remain CC BY-SA 4.0 and are "
                "not relicensed as NonCommercial. CC BY-SA 4.0 and "
                "CC BY-NC-SA 4.0 are not automatically compatible; this "
                "release uses CC BY-NC-SA 4.0 as a conservative outbound "
                "policy for the adapter as a whole."
            ),
        },
        "data_redistributed": False,
        "training_data": {
            "source": attribution_summary["source"],
            "snapshot_date": "2026-12-03",
            "pages_total": len(pages),
            "pages_by_language": {"en": en_pages, "zh": zh_pages},
            "licenses": {
                "en": "CC BY-SA 4.0 unless otherwise noted",
                "zh": "Mixed: CC BY-NC-SA 3.0 and CC BY-SA 3.0",
            },
            "snapshot_sha256": {
                "en": snapshots["en"]["sha256"],
                "zh": snapshots["zh"]["sha256"],
            },
            "redistributed": False,
            "attribution_file": "attribution/pages.csv",
        },
        "training": {
            "train_examples": metrics.get("train_examples"),
            "validation_examples": metrics.get("validation_examples"),
            "epochs": metrics.get("epochs"),
            "learning_rate": metrics.get("learning_rate"),
            "max_length": metrics.get("max_length"),
            "batch_size": metrics.get("batch_size"),
            "gradient_accumulation": metrics.get("gradient_accumulation"),
            "load_in_4bit": metrics.get("load_in_4bit"),
            "trainable_parameters": metrics.get("trainable_parameters"),
            "total_parameters": metrics.get("total_parameters"),
            "best_validation_loss": metrics.get("best_validation_loss"),
        },
        "files": files,
        "notes": [
            "No Wiki text, snapshot, derived index, dataset or base-model "
            "weight is included.",
            "adapter_config.json base_model_name_or_path points to "
            "Qwen/Qwen2.5-1.5B-Instruct.",
            "training_metrics.json local paths were replaced with neutral "
            "descriptions.",
            "Source labels in metadata are unified as "
            "数据来源GTNH中文与英文wiki; per-page URL, title, updated time "
            "and license are retained for CC attribution.",
            "Weights are non-commercial because the training data includes "
            "CC BY-NC-SA 3.0 content.",
            "The adapter is offered under CC BY-NC-SA 4.0 as a conservative "
            "outbound policy. English Wiki source pages remain CC BY-SA 4.0 "
            "and are not relicensed as NC; the two licenses are not "
            "automatically compatible. Strict compliance requires NC-only "
            "training data or additional permission from the English Wiki "
            "rightsholders.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", required=True, type=Path)
    parser.add_argument("--name", default=None)
    parser.add_argument("--created-at", default=None)
    args = parser.parse_args()

    release: Path = args.release_dir
    name = args.name or release.name
    created_at = args.created_at or (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    )

    manifest = build_manifest(release, name, created_at)
    output = release / "manifest.json"
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output} ({len(manifest['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

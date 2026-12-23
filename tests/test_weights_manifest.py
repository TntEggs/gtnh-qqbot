"""Tests for the open-weights release manifest builder."""

from __future__ import annotations

import json

from scripts import build_weights_manifest as manifest


def _write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_manifest_records_license_and_hashes_without_itself(tmp_path) -> None:
    release = tmp_path / "release"
    _write(
        release / "adapters" / "gtnh" / "adapter_config.json",
        json.dumps(
            {
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "target_modules": ["q_proj"],
                "base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct",
            }
        ),
    )
    _write(
        release / "adapters" / "gtnh" / "training_metrics.json",
        json.dumps(
            {
                "train_examples": 2,
                "validation_examples": 1,
                "epochs": 1.0,
            }
        ),
    )
    (release / "adapters" / "gtnh" / "adapter_model.safetensors").write_bytes(
        b"not-a-real-adapter"
    )
    _write(
        release / "attribution" / "pages.csv",
        "language,pageid,title,url,updated,license,license_note,source_snapshot\n"
        "en,1,A,https://example.test/en,2026,CC BY-SA 4.0,note,en.jsonl\n"
        "zh,2,B,https://example.test/zh,2026,CC BY-NC-SA 3.0,note,zh.jsonl\n",
    )
    _write(
        release / "attribution" / "summary.json",
        json.dumps(
            {
                "source": "数据来源GTNH中文与英文wiki",
                "snapshots": {
                    "en": {"sha256": "en-hash"},
                    "zh": {"sha256": "zh-hash"},
                }
            }
        ),
    )

    built = manifest.build_manifest(
        release, "test-release", "2026-12-07T00:00:00+00:00"
    )

    assert built["weights_license"]["commercial_use"] is False
    assert "not automatically compatible" in built["weights_license"][
        "source_license_note"
    ]
    assert built["data_redistributed"] is False
    assert built["training_data"]["pages_total"] == 2
    assert built["training_data"]["pages_by_language"] == {"en": 1, "zh": 1}
    assert built["training_data"]["source"] == "数据来源GTNH中文与英文wiki"
    assert built["training_data"]["snapshot_sha256"]["en"] == "en-hash"
    assert built["adapter"]["rank"] == 16

    paths = {entry["path"] for entry in built["files"]}
    assert "manifest.json" not in paths
    assert "adapters/gtnh/adapter_model.safetensors" in paths
    assert all(len(entry["sha256"]) == 64 for entry in built["files"])

"""Regression tests for the GTNH glossary dataset exporter."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_gtnh_glossary_dataset.py"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_export(output: Path) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_export_contains_key_aliases(tmp_path: Path) -> None:
    run_export(tmp_path)

    aliases = read_jsonl(tmp_path / "aliases.jsonl")
    by_alias = {}
    for row in aliases:
        by_alias.setdefault(row["alias"], []).append(row)

    jinzhuang = by_alias["进装"]
    assert any(row["target"] == "进阶装配线" for row in jinzhuang)
    assert any(row.get("abbreviation") == "AAL" for row in jinzhuang)

    dianzhuang = by_alias["电装"]
    assert any(row["target"] == "电路装配线" for row in dianzhuang)
    assert any(row["target"] == "电路组装机" for row in dianzhuang)

    assert any(row["alias"] == "大冰箱" and row["target"] == "真空冷冻机" for row in aliases)
    assert any(row["alias"] == "六级水" and row["target"] == "高能激光净化单元" for row in aliases)

    umv = [row for row in aliases if row["alias"] == "UMV" and row["alias_type"] == "voltage_tier"]
    assert len(umv) == 1
    assert "134,217,728 EU/t" in umv[0]["description"]
    assert not any(row["alias"] == "OpV" and row["alias_type"] == "voltage_tier" for row in aliases)


def test_ambiguous_electrical_assembly_has_two_targets(tmp_path: Path) -> None:
    run_export(tmp_path)
    ambiguous = {
        row["alias"]: row for row in read_jsonl(tmp_path / "ambiguous.jsonl")
    }
    targets = {item["target"] for item in ambiguous["电装"]["possible_targets"]}
    assert targets == {"电路装配线", "电路组装机"}


def test_sft_splits_are_valid_and_disjoint(tmp_path: Path) -> None:
    run_export(tmp_path)

    seen_ids: set[str] = set()
    seen_users: set[str] = set()
    split_by_key: dict[str, str] = {}
    total = 0
    for split in ("train", "validation", "test"):
        rows = read_jsonl(tmp_path / f"{split}.jsonl")
        assert rows, f"{split} should not be empty"
        for row in rows:
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            messages = row["messages"]
            assert [message["role"] for message in messages] == [
                "system",
                "user",
                "assistant",
            ]
            assert messages[1]["content"] not in seen_users
            seen_users.add(messages[1]["content"])
            assert "None" not in messages[2]["content"]
            assert messages[2]["content"].strip()
            split_key = row.get("split_key") or row["id"]
            assert split_by_key.setdefault(split_key, split) == split
            total += 1

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["sft_rows"] == total
    assert manifest["counts"]["train"] + manifest["counts"]["validation"] + manifest["counts"]["test"] == total


def test_export_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    run_export(first)
    run_export(second)

    for name in ("aliases.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl"):
        assert file_sha256(first / name) == file_sha256(second / name)

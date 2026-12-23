"""Export locally collected player feedback into review and SFT buckets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = (
    "你是 GTNH 2.9 助手。使用简体中文直接回答；先给可执行结论，"
    "再说明依据和下一步；不访问 AE，不编造未提供的状态或数值。"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def sft_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "feedback:" + str(row.get("created_at", "")),
        "sources": ["player_feedback"],
        "kind": "player_feedback_accepted",
        "feedback_score": row.get("score"),
        "feedback_comment": row.get("comment", ""),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(row.get("question", "")).strip()},
            {
                "role": "assistant",
                "content": str(row.get("answer", "")).strip(),
            },
        ],
    }


def negative_candidate(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "negative:" + str(row.get("created_at", "")),
        "schema": "gtnh_negative_feedback_candidate.v1",
        "training_role": "negative",
        "pair_status": "needs_chosen_correction",
        "feedback_score": row.get("score"),
        "rejection_reason": row.get("comment", ""),
        "prompt": str(row.get("question", "")).strip(),
        "rejected": str(row.get("answer", "")).strip(),
        "route": row.get("route", {}),
        "sources": row.get("sources", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "player_feedback.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "player_feedback_export",
    )
    args = parser.parse_args()

    rows = [
        row
        for row in read_jsonl(args.input)
        if str(row.get("question", "")).strip()
        and str(row.get("answer", "")).strip()
        and isinstance(row.get("score"), int)
        and 1 <= int(row["score"]) <= 5
    ]
    unique: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["question"]).strip(),
            str(row["answer"]).strip(),
            int(row["score"]),
        )
        unique[key] = row
    rows = list(unique.values())
    accepted = [row for row in rows if int(row["score"]) >= 4]
    neutral = [row for row in rows if int(row["score"]) == 3]
    rejected = [row for row in rows if int(row["score"]) <= 2]
    write_jsonl(
        args.output / "accepted_sft.jsonl",
        [sft_record(row) for row in accepted],
    )
    write_jsonl(args.output / "neutral_review.jsonl", neutral)
    write_jsonl(args.output / "rejected_review.jsonl", rejected)
    write_jsonl(
        args.output / "negative_candidates.jsonl",
        [negative_candidate(row) for row in rejected],
    )
    manifest = {
        "schema": "gtnh_player_feedback_export.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": args.input.name,
        "counts": {
            "all": len(rows),
            "accepted_sft": len(accepted),
            "neutral_review": len(neutral),
            "rejected_review": len(rejected),
            "negative_candidates": len(rejected),
        },
        "score_counts": dict(sorted(Counter(int(row["score"]) for row in rows).items())),
        "policy": {
            "scores_4_5": "candidate SFT only after deduplication",
            "score_3": "human review",
            "scores_1_2": (
                "DPO/preference negative candidates; requires a chosen correction "
                "before training and must never be imitated as SFT"
            ),
            "raw_chat_included": False,
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Inspect and label uncertain screenshots for the CNN training set."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.image_review_queue import (  # noqa: E402
    REVIEW_LABELS,
    confirm_pending_image,
    finalize_remaining_as_negative,
    load_queue,
    review_folders,
    rewrite_queue,
    stage_pending_images,
    sync_confirmed_items,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--queue",
        type=Path,
        default=ROOT / "data" / "image_review" / "pending.jsonl",
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=ROOT / "data" / "image_review",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("summary")
    subparsers.add_parser("stage")
    subparsers.add_parser("sync")
    finalize_parser = subparsers.add_parser("finalize-remaining")
    finalize_parser.add_argument(
        "--negative-label",
        choices=list(REVIEW_LABELS),
        default="not_minecraft",
    )
    finalize_parser.add_argument("--confirm", action="store_true")
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "image_review" / "pending.csv",
    )
    label_parser = subparsers.add_parser("label")
    label_parser.add_argument("--message-id", required=True)
    label_parser.add_argument("--image-hash", required=True)
    label_parser.add_argument(
        "--label",
        required=True,
        choices=list(REVIEW_LABELS),
    )
    args = parser.parse_args()

    items = load_queue(args.queue)
    pending = [item for item in items if item.get("status") == "pending"]
    folders = review_folders(args.review_dir)
    if args.command == "stage":
        staged, missing = stage_pending_images(items, folders["unconfirmed"])
        rewrite_queue(args.queue, items)
        print(
            json.dumps(
                {
                    "staged": staged,
                    "missing": missing,
                    "unconfirmed_dir": str(folders["unconfirmed"]),
                },
                ensure_ascii=False,
            )
        )
        return
    if args.command == "sync":
        synchronized, unmatched = sync_confirmed_items(
            items, folders["confirmed"]
        )
        rewrite_queue(args.queue, items)
        print(
            json.dumps(
                {"synchronized": synchronized, "unmatched": unmatched},
                ensure_ascii=False,
            )
        )
        return
    if args.command == "finalize-remaining":
        if not args.confirm:
            parser.error("Pass --confirm to move every remaining image.")
        synchronized, unmatched_confirmed = sync_confirmed_items(
            items, folders["confirmed"]
        )
        moved, unmatched_unconfirmed = finalize_remaining_as_negative(
            items,
            unconfirmed_dir=folders["unconfirmed"],
            confirmed_dir=folders["confirmed"],
            negative_label=args.negative_label,
        )
        rewrite_queue(args.queue, items)
        print(
            json.dumps(
                {
                    "synchronized_confirmed": synchronized,
                    "moved_to_negative": moved,
                    "negative_label": args.negative_label,
                    "unmatched_confirmed": unmatched_confirmed,
                    "unmatched_unconfirmed": unmatched_unconfirmed,
                    "remaining_pending": sum(
                        item.get("status") == "pending" for item in items
                    ),
                },
                ensure_ascii=False,
            )
        )
        return
    if args.command == "summary":
        print(
            json.dumps(
                {
                    "pending": len(pending),
                    "unconfirmed_dir": str(folders["unconfirmed"]),
                    "confirmed_dir": str(folders["confirmed"]),
                },
                ensure_ascii=False,
            )
        )
        for item in pending:
            print(
                f"{item['message_id']} {item['image_hash']} "
                f"{item.get('reason')} {item.get('source_path')}"
            )
        return

    if args.command == "export":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "message_id",
            "image_hash",
            "timestamp",
            "reason",
            "source_path",
            "staged_path",
            "text_label",
        ]
        with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in pending:
                writer.writerow({field: item.get(field, "") for field in fields})
        print(args.output)
        return

    match = next(
        (
            item
            for item in pending
            if str(item.get("message_id")) == args.message_id
            and str(item.get("image_hash")) == args.image_hash.lower()
        ),
        None,
    )
    if match is None:
        parser.error("Pending image was not found.")
    try:
        destination = confirm_pending_image(
            match,
            label=args.label,
            confirmed_dir=folders["confirmed"],
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))
    rewrite_queue(args.queue, items)
    remaining = sum(item.get("status") == "pending" for item in items)
    print(json.dumps({"reviewed": args.message_id, "remaining": remaining}))


if __name__ == "__main__":
    main()

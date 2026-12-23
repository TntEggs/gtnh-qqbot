"""Inspect or manually exercise the group-image inbox."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.chat_image_inbox import ChatImageInbox  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.getenv(
                "CHAT_IMAGE_INBOX_DIR",
                ROOT / "data" / "chat_image_inbox",
            )
        ),
    )
    parser.add_argument("--batch-size", type=int, default=30)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    save_parser = subparsers.add_parser("save")
    save_parser.add_argument("path", type=Path)
    save_parser.add_argument("--message-id", required=True)
    save_parser.add_argument("--group-id", required=True)
    args = parser.parse_args()

    inbox = ChatImageInbox(args.root, batch_size=args.batch_size)
    if args.command == "status":
        print(json.dumps(inbox.status(), ensure_ascii=False, indent=2))
        return
    result = inbox.save_path(
        args.path,
        message_id=args.message_id,
        group_id=args.group_id,
    )
    print(
        json.dumps(
            {
                "saved": result.saved.as_dict() if result.saved else None,
                "duplicate": result.duplicate,
                "review_batch": (
                    result.review_batch.as_dict()
                    if result.review_batch
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Inspect or manually exercise the group-conversation inbox."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.chat_classifier import load_classifier  # noqa: E402
from src.perception.chat_message_inbox import ChatConversationInbox  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.getenv(
                "CHAT_MESSAGE_INBOX_DIR",
                ROOT / "data" / "chat_message_inbox",
            )
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("CHAT_MESSAGE_BATCH_SIZE", "500")),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "gtnh_chat_classifier.joblib",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    save_parser = subparsers.add_parser("save-text")
    save_parser.add_argument("text")
    save_parser.add_argument("--message-id", required=True)
    save_parser.add_argument("--group-id", required=True)
    save_parser.add_argument("--sender-id", default="")
    args = parser.parse_args()

    classifier = load_classifier(args.model) if args.model.exists() else None
    inbox = ChatConversationInbox(
        args.root,
        batch_size=args.batch_size,
        classifier_payload=classifier,
    )
    if args.command == "status":
        print(json.dumps(inbox.status(), ensure_ascii=False, indent=2))
        return
    result = inbox.save_text(
        args.text,
        message_id=args.message_id,
        group_id=args.group_id,
        sender_id=args.sender_id,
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

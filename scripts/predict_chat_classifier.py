"""Run the trained GTNH-vs-daily classifier from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.chat_classifier import load_classifier, predict_text  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="Current QQ message text")
    parser.add_argument(
        "--context",
        action="append",
        default=[],
        help="Earlier message, oldest first; repeat to add more context",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "gtnh_chat_classifier.joblib",
    )
    args = parser.parse_args()

    payload = load_classifier(args.model)
    result = predict_text(payload, args.text, args.context)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

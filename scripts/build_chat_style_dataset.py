"""Build the privacy-scrubbed QQ group language-style instruction dataset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chat_style.dataset import (  # noqa: E402
    BuildConfig,
    build_records,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from src.chat_style.prompts import SYSTEM_PROMPT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "datasets" / "gtnh_qq_REDACTED_QQ_GROUP_binary" / "chat_binary_dataset.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "datasets" / "gtnh_qq_chat_style_lora",
    )
    parser.add_argument("--max-context-messages", type=int, default=6)
    parser.add_argument("--max-context-chars", type=int, default=260)
    args = parser.parse_args()

    source_rows = read_jsonl(args.source)
    records, stats = build_records(
        source_rows,
        config=BuildConfig(
            max_context_messages=args.max_context_messages,
            max_context_chars=args.max_context_chars,
        ),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in records.items():
        write_jsonl(args.output_dir / f"{split}.jsonl", rows)

    manifest = {
        "schema": "qq_group_style_sft.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "path": args.source.relative_to(ROOT).as_posix()
            if args.source.is_relative_to(ROOT)
            else str(args.source),
            "sha256": sha256_file(args.source),
        },
        "system_prompt": SYSTEM_PROMPT,
        "task": "continue_a_qq_group_conversation_in_the_group_style",
        "loss": "assistant_completion_only",
        "privacy": {
            "sender_names_included": False,
            "qq_ids_removed": True,
            "mentions_removed": True,
            "urls_removed": True,
            "media_file_ids_removed": True,
            "bot_announcements_excluded": True,
        },
        "split_policy": "inherited conversation-block split; duplicate targets only remain in the first split seen",
        "filter": {
            "target_chars": [1, 96],
            "max_context_messages": args.max_context_messages,
            "max_context_item_chars": 120,
            "max_context_chars": args.max_context_chars,
        },
        "statistics": stats,
    }
    (args.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = f"""# GTNH QQ 群语言风格 SFT 数据集

由群聊结构化记录构建，训练目标是匹配群聊整体口吻，不是学习某位群友身份。

- 训练：{stats['records']['train']:,}
- 验证：{stats['records']['validation']:,}
- 测试：{stats['records']['test']:,}
- 每条样本：群聊上下文 -> 下一条真实回复
- 训练损失只计算 assistant 回复，system/user 提示不计损失

## 隐私处理

发送者昵称与 QQ 号不进入样本；@、长数字、链接、邮箱、媒体文件 ID 和机器人宣发会被移除或过滤。上下文中的发送者只映射为“群友A/B/C”。

## 用途

该数据集用于 `scripts/train_chat_style_lora.py`。验证/测试集沿用原会话块切分，并去除与训练目标文本重复的项目，避免直接复述泄漏。
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

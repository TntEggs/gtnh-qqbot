from __future__ import annotations

import unittest

from src.chat_style.dataset import build_records, clean_text, target_is_usable
from src.chat_style.prompts import SYSTEM_PROMPT, build_user_prompt


class ChatStyleDatasetTests(unittest.TestCase):
    def test_clean_text_removes_qq_identifiers_and_media_ids(self) -> None:
        value = "@张三 看这个 https://example.com 123456789 [图片] ABCDEF0123456789ABCDEF.png"
        cleaned = clean_text(value)
        self.assertNotIn("@张三", cleaned)
        self.assertNotIn("example.com", cleaned)
        self.assertNotIn("123456789", cleaned)
        self.assertNotIn("ABCDEF0123456789", cleaned)

    def test_clean_text_collapses_parser_duplicate(self) -> None:
        self.assertEqual(clean_text("这机器又炸了 [text] 这机器又炸了"), "这机器又炸了")
        self.assertEqual(
            clean_text("这东西要梯子 [reply] 这东西要梯子"),
            "这东西要梯子",
        )

    def test_clean_text_removes_known_sender_names(self) -> None:
        self.assertEqual(
            clean_text(
                "@Tnt_Eggs Tnt_Eggs 来看这个",
                sensitive_terms={"Tnt_Eggs"},
            ),
            "[群友] [群友] 来看这个",
        )

    def test_target_filters_bot_media_and_private_text(self) -> None:
        self.assertFalse(target_is_usable("[图片] 123.png"))
        self.assertFalse(target_is_usable("这机器又炸了 [media_placeholder] content_type=6"))
        self.assertTrue(target_is_usable("这机器又炸了"))
        self.assertTrue(target_is_usable("草", "普通群友"))
        self.assertFalse(target_is_usable("今天吃什么", "宣发bot"))
        self.assertFalse(target_is_usable("@群友 今天吃什么"))

    def test_build_records_uses_anonymous_context_and_split(self) -> None:
        rows = [
            {
                "id": "1",
                "timestamp": 1,
                "sender": "Alice",
                "text": "今天机器又停了",
                "split": "train",
                "block_id": 1,
                "label": "gtnh_server_issue",
            },
            {
                "id": "2",
                "timestamp": 2,
                "sender": "Bob",
                "text": "先看维护仓吧",
                "split": "train",
                "block_id": 1,
                "label": "gtnh_server_issue",
            },
        ]
        records, stats = build_records(rows)
        self.assertEqual(len(records["train"]), 1)
        self.assertEqual(stats["records"]["train"], 1)
        messages = records["train"][0]["messages"]
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
        self.assertIn("群友A：今天机器又停了", messages[1]["content"])
        self.assertEqual(messages[2]["content"], "先看维护仓吧")
        self.assertNotIn("Alice", str(messages))
        self.assertNotIn("Bob", str(messages))

    def test_user_prompt_labels_plain_context(self) -> None:
        prompt = build_user_prompt(["机器炸了", "先别加电"])
        self.assertIn("群友1：机器炸了", prompt)
        self.assertIn("群友2：先别加电", prompt)
        self.assertIn("只输出要发到群里的那句话", prompt)


if __name__ == "__main__":
    unittest.main()

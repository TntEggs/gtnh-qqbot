from __future__ import annotations

import unittest

from src.chat_style.prompts import build_user_prompt


class ChatStylePromptTests(unittest.TestCase):
    def test_plain_incoming_messages_become_numbered_context(self) -> None:
        prompt = build_user_prompt(["今晚开服吗", "应该能开"])
        self.assertIn("群友1：今晚开服吗", prompt)
        self.assertIn("群友2：应该能开", prompt)

    def test_existing_alias_is_preserved(self) -> None:
        prompt = build_user_prompt("群友C：这机器又炸了\n群友A：先断电")
        self.assertIn("群友C：这机器又炸了", prompt)
        self.assertNotIn("群友1：群友C", prompt)

    def test_context_is_limited_to_last_eight_messages(self) -> None:
        prompt = build_user_prompt([f"消息{i}" for i in range(12)])
        self.assertNotIn("消息0", prompt)
        self.assertIn("消息11", prompt)


if __name__ == "__main__":
    unittest.main()

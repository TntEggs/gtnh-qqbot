from __future__ import annotations

import unittest

from scripts.evaluate_chat_style_lora import completion_metrics


class ChatStyleEvaluationTests(unittest.TestCase):
    def test_completion_metrics_detect_chat_like_short_replies(self) -> None:
        metrics = completion_metrics(["草", "先看维护仓吧", "🤫"])
        self.assertEqual(metrics["count"], 3)
        self.assertEqual(metrics["single_line_rate"], 1.0)
        self.assertEqual(metrics["assistantism_rate"], 0.0)
        self.assertGreater(metrics["emoji_rate"], 0)

    def test_completion_metrics_detect_assistant_style(self) -> None:
        metrics = completion_metrics(["首先，我建议你检查维护仓。"])
        self.assertEqual(metrics["assistantism_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()

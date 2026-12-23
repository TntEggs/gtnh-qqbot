from __future__ import annotations

import torch

from scripts.train_base_situation_lora import (
    encode_record,
    iter_encoded_batches,
    resolve_training_profile,
)


class _Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
        return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 98, 99, 100]])


def test_long_prompt_truncation_preserves_assistant_labels() -> None:
    encoded = encode_record(
        _Tokenizer(),
        {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
            ]
        },
        max_length=5,
    )

    assert encoded["input_ids"].tolist() == [9, 10, 98, 99, 100]
    assert encoded["labels"].tolist() == [-100, -100, 98, 99, 100]


def test_7b_8gb_profile_uses_low_vram_qlora_settings() -> None:
    profile = resolve_training_profile("7b-8gb")

    assert profile.max_length == 512
    assert profile.batch_size == 1
    assert profile.gradient_accumulation == 16
    assert profile.lora_r == 8
    assert profile.lora_alpha == 16
    assert profile.load_in_4bit is True
    assert profile.gradient_checkpointing is True
    assert profile.target_modules == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )


def test_iter_encoded_batches_tokenizes_on_demand() -> None:
    rows = [
        {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": f"question {index}"},
                {"role": "assistant", "content": f"answer {index}"},
            ]
        }
        for index in range(3)
    ]

    batches = list(
        iter_encoded_batches(
            rows,
            _Tokenizer(),
            max_length=16,
            batch_size=2,
            pad_id=0,
        )
    )

    assert len(batches) == 2
    assert batches[0]["input_ids"].shape == (2, 13)
    assert batches[1]["input_ids"].shape == (1, 13)

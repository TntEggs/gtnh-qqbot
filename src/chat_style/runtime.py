"""Small inference wrapper for the QQ group style LoRA."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .prompts import SYSTEM_PROMPT, build_user_prompt

_UNWANTED_PREFIX = re.compile(
    r"^(?:群友[A-Z]?\s*[:：]\s*|assistant\s*[:：]\s*|回复\s*[:：]\s*)",
    re.I,
)


class ChatStyleGenerator:
    def __init__(
        self,
        base_model_dir: str | Path,
        adapter_dir: str | Path,
        *,
        load_in_4bit: bool = True,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_dir,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: dict[str, Any] = {
            "device_map": {"": 0 if self.device.type == "cuda" else "cpu"},
            "trust_remote_code": True,
        }
        if load_in_4bit and self.device.type == "cuda":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["dtype"] = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(base_model_dir, **kwargs)
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    def reply(
        self,
        context: str | list[str],
        *,
        topic: str | None = None,
        max_new_tokens: int = 48,
        temperature: float = 0.85,
        top_p: float = 0.9,
        seed: int | None = None,
    ) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(context, topic)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.08,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        completion = self.tokenizer.decode(
            output[0, encoded["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        ).strip()
        completion = _UNWANTED_PREFIX.sub("", completion)
        lines = [line.strip() for line in completion.splitlines() if line.strip()]
        return lines[0] if lines else ""

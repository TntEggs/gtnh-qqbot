"""One-shot held-out loss comparison for knowledge LoRA adapters."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def encode_record(
    tokenizer: Any,
    record: dict[str, Any],
    max_length: int,
) -> dict[str, torch.Tensor]:
    prompt_ids = tokenizer.apply_chat_template(
        record["messages"][:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    full_ids = tokenizer.apply_chat_template(
        record["messages"],
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
    )
    input_ids = full_ids[0][:max_length]
    labels = input_ids.clone()
    labels[: min(prompt_ids.shape[-1], labels.shape[-1])] = -100
    return {"input_ids": input_ids, "labels": labels}


def collate(
    rows: list[dict[str, torch.Tensor]],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    length = max(row["input_ids"].shape[-1] for row in rows)
    input_ids = []
    labels = []
    attention_masks = []
    for row in rows:
        padding = length - row["input_ids"].shape[-1]
        input_ids.append(
            torch.cat(
                [
                    row["input_ids"],
                    torch.full((padding,), pad_id, dtype=torch.long),
                ]
            )
        )
        labels.append(
            torch.cat(
                [
                    row["labels"],
                    torch.full((padding,), -100, dtype=torch.long),
                ]
            )
        )
        attention_masks.append(
            torch.cat(
                [
                    torch.ones(row["input_ids"].shape[-1], dtype=torch.long),
                    torch.zeros(padding, dtype=torch.long),
                ]
            )
        )
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_masks),
    }


def evaluate_adapter(
    *,
    adapter: Path,
    base_model: Path,
    records: list[dict[str, Any]],
    max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=quantization,
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    encoded = [
        encode_record(tokenizer, record, max_length)
        for record in records
    ]
    batches = [
        collate(encoded[index : index + batch_size], tokenizer.pad_token_id)
        for index in range(0, len(encoded), batch_size)
    ]
    losses = []
    correct = 0
    token_count = 0
    with torch.inference_mode():
        for batch in batches:
            moved = {
                key: value.to("cuda")
                for key, value in batch.items()
            }
            output = model(**moved)
            losses.append(float(output.loss.detach().cpu()))
            logits = output.logits[:, :-1, :]
            labels = moved["labels"][:, 1:]
            selected = labels != -100
            predictions = logits.argmax(dim=-1)
            correct += int((predictions[selected] == labels[selected]).sum())
            token_count += int(selected.sum())
    loss = sum(losses) / max(1, len(losses))
    del model
    del base
    torch.cuda.empty_cache()
    return {
        "adapter": str(adapter),
        "examples": len(records),
        "loss": loss,
        "perplexity": math.exp(min(loss, 20)),
        "token_accuracy": correct / max(1, token_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=ROOT / "datasets" / "gtnh_knowledge_v7_mixed" / "validation.jsonl",
    )
    parser.add_argument(
        "--adapter",
        action="append",
        type=Path,
        default=None,
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    adapters = args.adapter or [
        ROOT / "models" / "gtnh_knowledge_lora_v6_local_qwen3",
        ROOT / "models" / "gtnh_knowledge_lora_v8_80_20",
    ]
    records = read_jsonl(args.test_file)
    results = [
        evaluate_adapter(
            adapter=adapter,
            base_model=args.base_model,
            records=records,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        for adapter in adapters
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

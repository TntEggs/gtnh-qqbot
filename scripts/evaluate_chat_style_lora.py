"""Evaluate style loss and generate comparable base/adapter samples."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]

_PREFIX = re.compile(
    r"^(?:群友[A-Z]?\s*[:：]\s*|assistant\s*[:：]\s*|回复\s*[:：]\s*)",
    re.I,
)
_ASSISTANTISM = re.compile(
    r"(?:首先|其次|总的来说|希望对你有帮助|作为一个|建议你|需要我帮你)",
)
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]",
)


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
) -> dict[str, torch.Tensor] | None:
    prompt_ids = tokenizer.apply_chat_template(
        record["messages"][:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )[0]
    full_ids = tokenizer.apply_chat_template(
        record["messages"],
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
    )[0]
    prompt_length = int(prompt_ids.shape[-1])
    completion_ids = full_ids[prompt_length:]
    if completion_ids.shape[-1] >= max_length:
        return None
    prompt_ids = prompt_ids[-(max_length - completion_ids.shape[-1]) :]
    input_ids = torch.cat([prompt_ids, completion_ids])
    labels = torch.cat(
        [
            torch.full((prompt_ids.shape[-1],), -100, dtype=torch.long),
            completion_ids,
        ]
    )
    return {"input_ids": input_ids, "labels": labels}


def collate(rows: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    length = max(row["input_ids"].shape[-1] for row in rows)
    input_ids = []
    labels = []
    masks = []
    for row in rows:
        padding = length - row["input_ids"].shape[-1]
        input_ids.append(
            torch.cat(
                [row["input_ids"], torch.full((padding,), pad_id, dtype=torch.long)]
            )
        )
        labels.append(
            torch.cat([row["labels"], torch.full((padding,), -100, dtype=torch.long)])
        )
        masks.append(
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
        "attention_mask": torch.stack(masks),
    }


@torch.inference_mode()
def evaluate_loss(
    model: Any,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> float | None:
    if not batches:
        return None
    losses = []
    for batch in batches:
        moved = {key: value.to(device) for key, value in batch.items()}
        losses.append(float(model(**moved).loss.detach().cpu()))
    return sum(losses) / len(losses)


def completion_metrics(texts: list[str]) -> dict[str, Any]:
    lengths = [len(text) for text in texts]
    return {
        "count": len(texts),
        "mean_chars": round(sum(lengths) / max(len(lengths), 1), 2),
        "median_chars": statistics.median(lengths) if lengths else 0,
        "single_line_rate": round(
            sum("\n" not in text for text in texts) / max(len(texts), 1), 4
        ),
        "emoji_rate": round(
            sum(bool(_EMOJI.search(text)) for text in texts) / max(len(texts), 1), 4
        ),
        "assistantism_rate": round(
            sum(bool(_ASSISTANTISM.search(text)) for text in texts) / max(len(texts), 1),
            4,
        ),
        "empty_rate": round(
            sum(not text.strip() for text in texts) / max(len(texts), 1), 4
        ),
    }


def generation_prompt(builder: Any, context: list[str]) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "你是QQ群里的普通群友，正在自然地接群聊。模仿这个群整体的聊天口吻："
                "短、直接、口语化，允许省略主语和标点，可以接梗或吐槽。"
                "不要解释，不要总结，只输出这一条群聊回复。"
            ),
        },
        {"role": "user", "content": builder(context)},
    ]
    return messages


def generate(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    device: torch.device,
    seed: int,
) -> str:
    random.seed(seed)
    torch.manual_seed(seed)
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    output = model.generate(
        **encoded,
        max_new_tokens=48,
        do_sample=True,
        temperature=0.85,
        top_p=0.9,
        repetition_penalty=1.08,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(
        output[0, encoded["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    ).strip()
    text = _PREFIX.sub("", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets" / "gtnh_qq_chat_style_lora",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_qq_chat_style_lora_v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "gtnh_qq_chat_style_lora_v1" / "evaluation.json",
    )
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--max-eval", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    test_rows = read_jsonl(args.dataset_dir / "test.jsonl")[: args.max_eval]
    encoded = [
        value
        for row in test_rows
        if (value := encode_record(tokenizer, row, args.max_length)) is not None
    ]
    batches = [
        collate(encoded[index : index + args.batch_size], tokenizer.pad_token_id)
        for index in range(0, len(encoded), args.batch_size)
    ]
    adapter_loss = evaluate_loss(model, batches, device)
    with model.disable_adapter():
        base_loss = evaluate_loss(model, batches, device)

    from src.chat_style.prompts import build_user_prompt

    prompts = [
        ["今晚开服吗", "应该能开吧"],
        ["谁把我AE的线剪了", "不是我"],
        ["这汉堡多少钱", "五块俩"],
        ["我的反应堆又红了", "先别碰"],
        ["要不要现在去挖矿", "等会吧"],
        ["那机器怎么又停了", "不知道啊"],
        ["今天不来了，困死", "睡吧"],
        ["群里还有活人吗", "有"],
    ]
    rows: list[dict[str, Any]] = []
    for index, context in enumerate(prompts):
        messages = generation_prompt(build_user_prompt, context)
        with model.disable_adapter():
            base_reply = generate(model, tokenizer, messages, device, 3000 + index)
        adapter_reply = generate(model, tokenizer, messages, device, 3000 + index)
        rows.append(
            {
                "context": context,
                "base": base_reply,
                "adapter": adapter_reply,
            }
        )

    reference = [row["messages"][-1]["content"] for row in test_rows]
    report = {
        "task": "qq_group_style_evaluation",
        "dataset_test_examples": len(test_rows),
        "evaluated_examples": len(encoded),
        "base_completion_loss": base_loss,
        "adapter_completion_loss": adapter_loss,
        "delta_loss": (
            adapter_loss - base_loss
            if adapter_loss is not None and base_loss is not None
            else None
        ),
        "base_perplexity": math.exp(base_loss) if base_loss is not None else None,
        "adapter_perplexity": (
            math.exp(adapter_loss) if adapter_loss is not None else None
        ),
        "reference_metrics": completion_metrics(reference),
        "base_metrics": completion_metrics([row["base"] for row in rows]),
        "adapter_metrics": completion_metrics([row["adapter"] for row in rows]),
        "samples": rows,
        "interpretation": (
            "Lower held-out completion loss and shorter, more conversational samples "
            "indicate style adaptation; sample quality still requires owner review."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Train a Qwen QLoRA adapter for QQ group-chat language style."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_record(
    tokenizer: Any,
    record: dict[str, Any],
    max_length: int,
) -> dict[str, torch.Tensor] | None:
    """Encode a chat record while keeping the completion intact."""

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
    if full_ids.shape[-1] <= prompt_length:
        return None
    completion_ids = full_ids[prompt_length:]
    if completion_ids.shape[-1] >= max_length:
        return None

    prompt_budget = max_length - completion_ids.shape[-1]
    prompt_ids = prompt_ids[-prompt_budget:]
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
            torch.cat([row["input_ids"], torch.full((padding,), pad_id, dtype=torch.long)])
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
def evaluate(
    model: Any,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for batch in batches:
        moved = {key: value.to(device) for key, value in batch.items()}
        loss = model(**moved).loss
        losses.append(float(loss.detach().cpu()))
    model.train()
    return sum(losses) / max(len(losses), 1)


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
        "--output-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_qq_chat_style_lora_v1",
    )
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
    )
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", action="store_false", dest="load_in_4bit")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--max-train",
        type=int,
        default=2000,
        help="Randomly retained training examples; use 0 for the entire split.",
    )
    parser.add_argument("--max-eval", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training configuration")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=quantization_config,
    )
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if args.gradient_checkpointing:
        if not args.load_in_4bit:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.enable_input_require_grads()

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.train()
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "trainable_parameters": trainable,
                "total_parameters": total,
                "ratio": round(trainable / total, 6),
            }
        ),
        flush=True,
    )

    train_rows = read_jsonl(args.dataset_dir / "train.jsonl")
    validation_rows = read_jsonl(args.dataset_dir / "validation.jsonl")
    test_rows = read_jsonl(args.dataset_dir / "test.jsonl")
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    if args.max_eval:
        validation_rows = validation_rows[: args.max_eval]
        test_rows = test_rows[: args.max_eval]
    random.Random(args.seed).shuffle(train_rows)

    skipped = {"train": 0, "validation": 0, "test": 0}

    def encode_rows(
        rows: list[dict[str, Any]],
        split: str,
    ) -> list[dict[str, torch.Tensor]]:
        encoded = []
        for row in rows:
            value = encode_record(tokenizer, row, args.max_length)
            if value is None:
                skipped[split] += 1
            else:
                encoded.append(value)
        return encoded

    encoded_train = encode_rows(train_rows, "train")
    encoded_validation = encode_rows(validation_rows, "validation")
    encoded_test = encode_rows(test_rows, "test")
    if not encoded_train:
        raise RuntimeError("No train examples fit within max_length")

    def make_batches(
        rows: list[dict[str, torch.Tensor]],
        batch_size: int,
    ) -> list[dict[str, torch.Tensor]]:
        return [
            collate(rows[index : index + batch_size], tokenizer.pad_token_id)
            for index in range(0, len(rows), batch_size)
        ]

    train_batches = make_batches(encoded_train, args.batch_size)
    validation_batches = make_batches(encoded_validation, args.batch_size)
    test_batches = make_batches(encoded_test, args.batch_size)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    optimization_steps = max(
        1,
        math.ceil(len(train_batches) * args.epochs / args.gradient_accumulation),
    )
    warmup_steps = max(1, int(optimization_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(optimization_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    loss_window = 0
    best_validation = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(math.ceil(args.epochs)):
        remainder = args.epochs - epoch
        usable = max(1, int(len(train_batches) * min(1.0, remainder)))
        for batch_index, batch in enumerate(train_batches[:usable]):
            moved = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**moved)
                loss = output.loss / args.gradient_accumulation
            loss.backward()
            running_loss += float(loss.detach().cpu()) * args.gradient_accumulation
            micro_step += 1
            loss_window += 1

            if (
                micro_step % args.gradient_accumulation == 0
                or batch_index == usable - 1
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0 or global_step == optimization_steps:
                    status = {
                        "step": global_step,
                        "optimization_steps": optimization_steps,
                        "epoch": epoch + 1,
                        "train_loss": round(running_loss / max(loss_window, 1), 5),
                        "lr": scheduler.get_last_lr()[0],
                        "elapsed_seconds": round(time.time() - started, 1),
                        "gpu_memory_allocated_gb": round(
                            torch.cuda.memory_allocated() / 1024**3, 2
                        ),
                    }
                    print(json.dumps(status), flush=True)
                    history.append(status)
                    running_loss = 0.0
                    loss_window = 0

        validation_loss = evaluate(model, validation_batches, device)
        print(
            json.dumps(
                {"epoch": epoch + 1, "validation_loss": round(validation_loss, 5)}
            ),
            flush=True,
        )
        history.append({"epoch": epoch + 1, "validation_loss": validation_loss})
        if validation_loss < best_validation:
            best_validation = validation_loss
            args.output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir / "tokenizer")
            print(
                json.dumps(
                    {
                        "saved_best": str(args.output_dir),
                        "validation_loss": validation_loss,
                    }
                ),
                flush=True,
            )

    test_loss = evaluate(model, test_batches, device) if test_batches else None
    metrics = {
        "task": "qq_group_style_lora",
        "base_model": str(args.base_model),
        "dataset_dir": str(args.dataset_dir),
        "train_examples": len(train_rows),
        "max_train_requested": args.max_train,
        "train_examples_encoded": len(encoded_train),
        "validation_examples": len(validation_rows),
        "validation_examples_encoded": len(encoded_validation),
        "test_examples": len(test_rows),
        "test_examples_encoded": len(encoded_test),
        "skipped_for_length": skipped,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "load_in_4bit": args.load_in_4bit,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_ratio": round(trainable / total, 6),
        "best_validation_loss": best_validation,
        "test_loss": test_loss,
        "elapsed_seconds": round(time.time() - started, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

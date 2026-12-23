"""Train a Qwen LoRA for GTNH base-situation diagnosis."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    max_length: int
    epochs: float
    learning_rate: float
    batch_size: int
    gradient_accumulation: int
    lora_r: int
    lora_alpha: int
    target_modules: tuple[str, ...]
    load_in_4bit: bool
    gradient_checkpointing: bool


TRAINING_PROFILES = {
    "legacy": TrainingProfile(
        name="legacy",
        max_length=1280,
        epochs=2.0,
        learning_rate=2e-4,
        batch_size=1,
        gradient_accumulation=8,
        lora_r=16,
        lora_alpha=32,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        load_in_4bit=True,
        gradient_checkpointing=True,
    ),
    "7b-8gb": TrainingProfile(
        name="7b-8gb",
        max_length=512,
        epochs=1.0,
        learning_rate=1e-4,
        batch_size=1,
        gradient_accumulation=16,
        lora_r=8,
        lora_alpha=16,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ),
        load_in_4bit=True,
        gradient_checkpointing=True,
    ),
}


def resolve_training_profile(name: str) -> TrainingProfile:
    try:
        return TRAINING_PROFILES[name]
    except KeyError as error:
        raise ValueError(f"unknown training profile: {name}") from error


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_record(tokenizer: Any, record: dict[str, Any], max_length: int) -> dict[str, torch.Tensor]:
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
    prompt_len = prompt_ids.shape[-1]
    prompt_tokens = prompt_ids[0]
    full = full_ids[0]
    answer_ids = full[prompt_len:]
    if answer_ids.shape[-1] >= max_length:
        answer_ids = answer_ids[:max_length]
        prompt_tokens = prompt_tokens[:0]
    else:
        available_prompt = max_length - answer_ids.shape[-1]
        prompt_tokens = prompt_tokens[-available_prompt:]
    input_ids = torch.cat([prompt_tokens, answer_ids])
    labels = input_ids.clone()
    labels[: prompt_tokens.shape[-1]] = -100
    return {"input_ids": input_ids, "labels": labels}


def collate(rows: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    length = max(row["input_ids"].shape[-1] for row in rows)
    input_ids = []
    labels = []
    masks = []
    for row in rows:
        padding = length - row["input_ids"].shape[-1]
        input_ids.append(torch.cat([row["input_ids"], torch.full((padding,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([row["labels"], torch.full((padding,), -100, dtype=torch.long)]))
        masks.append(torch.cat([torch.ones(row["input_ids"].shape[-1], dtype=torch.long), torch.zeros(padding, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(masks),
    }


def iter_encoded_batches(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    batch_size: int,
    pad_id: int,
):
    for start in range(0, len(rows), batch_size):
        encoded = [
            encode_record(tokenizer, row, max_length)
            for row in rows[start : start + batch_size]
        ]
        yield collate(encoded, pad_id)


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


@torch.inference_mode()
def evaluate_records(
    model: Any,
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    batch_size: int,
    pad_id: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for batch in iter_encoded_batches(
        rows,
        tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        pad_id=pad_id,
    ):
        moved = {key: value.to(device) for key, value in batch.items()}
        loss = model(**moved).loss
        losses.append(float(loss.detach().cpu()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=tuple(TRAINING_PROFILES),
        default="legacy",
        help="Hardware-oriented defaults; explicit flags below override them.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets" / "base_situation_lora")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_base_situation_lora_v1",
    )
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation", type=int, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument(
        "--low-ram",
        action="store_true",
        help=(
            "Tokenize one batch at a time instead of pre-creating tensors "
            "for the whole dataset."
        ),
    )
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-validation", type=int, default=0)
    parser.add_argument(
        "--resume-adapter",
        type=Path,
        default=None,
        help="Continue training an existing PEFT adapter instead of starting fresh.",
    )
    args = parser.parse_args()
    profile = resolve_training_profile(args.profile)
    max_length = (
        args.max_length if args.max_length is not None else profile.max_length
    )
    epochs = args.epochs if args.epochs is not None else profile.epochs
    learning_rate = args.lr if args.lr is not None else profile.learning_rate
    batch_size = (
        args.batch_size if args.batch_size is not None else profile.batch_size
    )
    gradient_accumulation = (
        args.gradient_accumulation
        if args.gradient_accumulation is not None
        else profile.gradient_accumulation
    )
    gradient_checkpointing = (
        args.gradient_checkpointing
        if args.gradient_checkpointing is not None
        else profile.gradient_checkpointing
    )
    load_in_4bit = (
        args.load_in_4bit
        if args.load_in_4bit is not None
        else profile.load_in_4bit
    )
    lora_r = args.lora_r if args.lora_r is not None else profile.lora_r
    lora_alpha = (
        args.lora_alpha
        if args.lora_alpha is not None
        else profile.lora_alpha
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training configuration")
    device = torch.device("cuda")
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    if load_in_4bit:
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
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
        quantization_config=quantization_config,
    )
    model.config.use_cache = False
    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if gradient_checkpointing:
        if not load_in_4bit:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if args.resume_adapter:
        model = PeftModel.from_pretrained(
            model,
            args.resume_adapter,
            is_trainable=True,
        )
    else:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=list(profile.target_modules),
        )
        model = get_peft_model(model, lora)
    model.train()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "profile": profile.name,
                "trainable_parameters": trainable,
                "total_parameters": total,
                "ratio": round(trainable / total, 6),
                "cuda_allocated_gb": round(
                    torch.cuda.memory_allocated() / 1024**3,
                    3,
                ),
                "cuda_reserved_gb": round(
                    torch.cuda.memory_reserved() / 1024**3,
                    3,
                ),
            }
        ),
        flush=True,
    )

    train_rows = read_jsonl(args.dataset_dir / "train.jsonl")
    validation_rows = read_jsonl(args.dataset_dir / "validation.jsonl")
    random.Random(args.seed).shuffle(train_rows)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    if args.max_validation:
        validation_rows = validation_rows[: args.max_validation]
    def make_batches(rows: list[dict[str, torch.Tensor]], batch_size: int) -> list[dict[str, torch.Tensor]]:
        return [collate(rows[index : index + batch_size], tokenizer.pad_token_id) for index in range(0, len(rows), batch_size)]

    if args.low_ram:
        train_batches = []
        validation_batches = []
    else:
        encoded_train = [
            encode_record(tokenizer, row, max_length) for row in train_rows
        ]
        encoded_validation = [
            encode_record(tokenizer, row, max_length)
            for row in validation_rows
        ]
        train_batches = make_batches(encoded_train, batch_size)
        validation_batches = make_batches(encoded_validation, batch_size)
    train_batch_count = math.ceil(len(train_rows) / batch_size)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    optimization_steps = math.ceil(
        train_batch_count * epochs / gradient_accumulation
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

    for epoch in range(math.ceil(epochs)):
        remainder = epochs - epoch
        epoch_fraction = min(1.0, remainder)
        usable = max(1, int(train_batch_count * epoch_fraction))
        if args.low_ram:
            random.Random(args.seed + epoch).shuffle(train_rows)
            batch_source = iter_encoded_batches(
                train_rows,
                tokenizer,
                max_length=max_length,
                batch_size=batch_size,
                pad_id=tokenizer.pad_token_id,
            )
        else:
            batch_source = iter(train_batches)
        for batch_index, batch in enumerate(batch_source):
            if batch_index >= usable:
                break
            moved = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**moved)
                loss = output.loss / gradient_accumulation
            loss.backward()
            running_loss += (
                float(loss.detach().cpu()) * gradient_accumulation
            )
            micro_step += 1
            loss_window += 1

            if (
                micro_step % gradient_accumulation == 0
                or batch_index == usable - 1
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0 or global_step == optimization_steps:
                    elapsed = time.time() - started
                    status = {
                        "step": global_step,
                        "optimization_steps": optimization_steps,
                        "epoch": epoch + 1,
                        "train_loss": round(running_loss / max(loss_window, 1), 5),
                        "lr": scheduler.get_last_lr()[0],
                        "elapsed_seconds": round(elapsed, 1),
                    }
                    print(json.dumps(status), flush=True)
                    history.append(status)
                    running_loss = 0.0
                    loss_window = 0

        # Persist the last trained adapter before expensive validation so an
        # interrupted evaluation cannot discard several minutes of training.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir / "tokenizer")
        if args.low_ram:
            validation_loss = evaluate_records(
                model,
                validation_rows,
                tokenizer,
                max_length=max_length,
                batch_size=batch_size,
                pad_id=tokenizer.pad_token_id,
                device=device,
            )
        else:
            validation_loss = evaluate(model, validation_batches, device)
        print(json.dumps({"epoch": epoch + 1, "validation_loss": round(validation_loss, 5)}), flush=True)
        history.append({"epoch": epoch + 1, "validation_loss": validation_loss})
        if validation_loss < best_validation:
            best_validation = validation_loss
            args.output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir / "tokenizer")
            print(json.dumps({"saved_best": str(args.output_dir), "validation_loss": validation_loss}), flush=True)

    metrics = {
        "profile": profile.name,
        "base_model": str(args.base_model),
        "dataset_dir": str(args.dataset_dir),
        "resume_adapter": (
            str(args.resume_adapter) if args.resume_adapter else None
        ),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "max_length": max_length,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "load_in_4bit": load_in_4bit,
        "gradient_checkpointing": gradient_checkpointing,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": list(profile.target_modules),
        "low_ram": args.low_ram,
        "encoded_tensors_preallocated": not args.low_ram,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_ratio": round(trainable / total, 6),
        "best_validation_loss": best_validation,
        "elapsed_seconds": round(time.time() - started, 1),
        "history": history,
    }
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

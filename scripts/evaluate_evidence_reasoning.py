"""Batch-evaluate grounded Qwen answers against held-out expected evidence."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.question_nlp import QuestionNLP
from src.base_advisor.reasoning_tool import QwenReasoningTool
from src.base_advisor.runtime import BaseSituationAdvisor

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def grounded_fields(record: dict[str, Any]) -> tuple[str, str, str] | None:
    messages = record.get("messages", [])
    if len(messages) < 3:
        return None
    user = str(messages[1].get("content", ""))
    expected = str(messages[2].get("content", "")).strip()
    if "已核对证据：" not in user or "问题：" not in user or not expected:
        return None
    _, remainder = user.split("已核对证据：", 1)
    evidence, question = remainder.rsplit("问题：", 1)
    evidence = evidence.strip()
    question = question.splitlines()[0].strip()
    if not evidence or not question:
        return None
    return question, evidence, expected


def answer_match(answer: str, expected: str) -> float:
    generic_markers = (
        "场景：",
        "精确配方、数量或概率应以",
        "英文提问可以回答",
        "信息不足时只能给条件分支",
        "更多信息可参考",
    )
    salient = "\n".join(
        line
        for line in expected.splitlines()
        if line.strip() and not any(marker in line for marker in generic_markers)
    )
    terms = QwenReasoningTool._question_terms(salient or expected)
    if not terms:
        return 0.0
    answer_terms = QwenReasoningTool._question_terms(answer)
    return len(terms & answer_terms) / len(terms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            ROOT
            / "datasets"
            / "gtnh_knowledge_v10_grounded"
            / "validation.jsonl"
        ),
    )
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument(
        "--reasoning-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--reasoning-adapter",
        type=Path,
        default=ROOT / "models" / "gtnh_reasoning_lora_v2_1p5b",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "reasoning" / "reasoning_eval_v1.json",
    )
    args = parser.parse_args()

    rows = [
        item
        for record in read_jsonl(args.dataset)
        if (item := grounded_fields(record)) is not None
    ]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]
    dist = ROOT / "dist" / "gtnh_qqbot_dual_lora_v9_80_20"
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
        adapter_dir=dist / "adapters" / "knowledge",
        style_adapter_dir=dist / "adapters" / "style",
        chat_model_path=dist / "classifiers" / "gtnh_chat_classifier.joblib",
        image_model_path=dist / "classifiers" / "gtnh_screenshot_classifier.pt",
        question_nlp_path=dist / "nlp" / "gtnh_question_nlp_v1.pt",
        semantic_router_path=dist / "router" / "gtnh_semantic_router_v1.npz",
        wiki_catalog_dir=dist / "knowledge",
        reasoning_model_dir=args.reasoning_model,
        reasoning_adapter_dir=args.reasoning_adapter,
        device="cuda",
    )
    classifier = QuestionNLP(dist / "nlp" / "gtnh_question_nlp_v1.pt")
    results = []
    for question, evidence, expected in rows:
        prediction = classifier.classify(question)
        task_type = (
            prediction.label
            if prediction.label
            in {"process", "mechanics", "recipe", "mixed", "planning"}
            else "mechanics"
        )
        route = {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
            "semantic_task": task_type,
            "task_type": task_type,
        }
        answer, meta = advisor._synthesize_from_evidence(
            question,
            route,
            evidence,
            ["heldout_validation_evidence"],
        )
        match = answer_match(answer, expected)
        passed = bool(meta.get("accepted")) and match >= args.threshold
        results.append(
            {
                "question": question,
                "task_type": task_type,
                "passed": passed,
                "accepted": bool(meta.get("accepted")),
                "backend": meta.get("backend"),
                "match": round(match, 4),
                "issues": (
                    meta.get("review", {}).get("issues", [])
                    if isinstance(meta.get("review"), dict)
                    else []
                ),
                "answer": answer,
            }
        )
    passed_count = sum(item["passed"] for item in results)
    summary = {
        "examples": len(results),
        "passed": passed_count,
        "pass_rate": passed_count / max(1, len(results)),
        "error_rate": 1 - passed_count / max(1, len(results)),
        "threshold": args.threshold,
        "accepted_by_reviewer": sum(item["accepted"] for item in results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "results"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Evaluate natural GTNH reasoning questions without using them for training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.runtime import BaseSituationAdvisor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=ROOT / "datasets" / "reasoning_capability_eval.json",
    )
    parser.add_argument(
        "--knowledge-adapter",
        type=Path,
        default=ROOT / "models" / "gtnh_knowledge_lora_v10_grounded",
    )
    parser.add_argument(
        "--reasoning-adapter",
        type=Path,
        default=ROOT / "models" / "gtnh_reasoning_lora_v2_1p5b",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "reasoning" / "reasoning_capability_eval.json",
    )
    args = parser.parse_args()

    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])
    dist = ROOT / "dist" / "gtnh_qqbot_dual_lora_v9_80_20"
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
        adapter_dir=args.knowledge_adapter,
        style_adapter_dir=dist / "adapters" / "style",
        chat_model_path=dist / "classifiers" / "gtnh_chat_classifier.joblib",
        image_model_path=dist / "classifiers" / "gtnh_screenshot_classifier.pt",
        question_nlp_path=dist / "nlp" / "gtnh_question_nlp_v1.pt",
        semantic_router_path=dist / "router" / "gtnh_semantic_router_v1.npz",
        wiki_catalog_dir=dist / "knowledge",
        wiki_snapshot_path=[
            dist / "knowledge" / "wiki_zh_snapshot.jsonl",
            dist / "knowledge" / "wiki_snapshot.jsonl",
        ],
        reasoning_model_dir=(
            ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct"
        ),
        reasoning_adapter_dir=args.reasoning_adapter,
        device="cuda",
    )
    results: list[dict[str, Any]] = []
    for case in cases:
        question = str(case["question"])
        result = advisor.diagnose(text=question)
        diagnosis = result.get("diagnosis", {})
        answer = str(diagnosis.get("answer", ""))
        missing = [
            term for term in case.get("required", []) if term not in answer
        ]
        forbidden = [
            term for term in case.get("forbidden", []) if term in answer
        ]
        ae_called = bool(
            result.get("observation", {})
            .get("services", {})
            .get("ae_inventory", {})
            .get("called")
        )
        synthesis = result.get("route", {}).get(
            "qwen_evidence_synthesis",
            {},
        )
        passed = not missing and not forbidden and not ae_called
        results.append(
            {
                "id": case["id"],
                "question": question,
                "passed": passed,
                "missing": missing,
                "forbidden": forbidden,
                "ae_called": ae_called,
                "model_accepted": bool(
                    isinstance(synthesis, dict)
                    and synthesis.get("accepted")
                ),
                "fallback": (
                    synthesis.get("fallback")
                    if isinstance(synthesis, dict)
                    else None
                ),
                "answer": answer,
            }
        )
    passed_count = sum(item["passed"] for item in results)
    summary = {
        "schema": "gtnh_reasoning_capability_result.v1",
        "examples": len(results),
        "passed": passed_count,
        "pass_rate": passed_count / max(1, len(results)),
        "error_rate": 1 - passed_count / max(1, len(results)),
        "model_accepted": sum(item["model_accepted"] for item in results),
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

"""Run repeatable real-model regressions for the single-model runtime."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.unified_runtime import UnifiedGTNHAdvisor  # noqa: E402

DEFAULT_CASES = (
    (
        "高炉烧东西太慢怎么办",
        ("超频", "炉温", "线圈", "并行", "供电", "维护"),
    ),
    (
        "EBF烧太慢怎么办",
        ("超频", "炉温", "线圈", "并行", "供电", "维护"),
    ),
    (
        "怎么给冰箱加速",
        ("吸热冰箱", "真空冷冻机", "速度", "超频", "并行"),
    ),
    (
        "净化水线",
        ("净化", "水", "机器", "流程"),
    ),
    (
        "DTPF怎么获得",
        ("DTPF", "超维度", "锻炉", "催化剂"),
    ),
    (
        "你好，今天聊两句",
        (),
    ),
)


def evaluate_case(
    advisor: UnifiedGTNHAdvisor,
    question: str,
    answer_terms: tuple[str, ...],
) -> dict[str, Any]:
    started = time.perf_counter()
    result = advisor.diagnose(
        text=question,
        max_new_tokens=320,
    )
    elapsed = time.perf_counter() - started
    answer = str(result["diagnosis"]["answer"])
    route = result["route"]
    term_hits = [term for term in answer_terms if term in answer]
    action_terms = ("先", "再", "下一步", "检查", "确认", "提高")
    checks = {
        "no_ae": route.get("scan_ae") is False,
        "single_model": route.get("single_model") is True,
        "no_nlp": route.get("nlp_used") is False,
        "has_answer": len(answer) >= 20,
        "has_action": not answer_terms or any(term in answer for term in action_terms),
        "relevant_terms": not answer_terms or bool(term_hits),
    }
    return {
        "question": question,
        "passed": all(checks.values()),
        "checks": checks,
        "task_type": route.get("task_type"),
        "route": route.get("route"),
        "wiki_titles": [
            item.get("title")
            for item in route.get("wiki_hits", [])
            if isinstance(item, dict)
        ],
        "term_hits": term_hits,
        "elapsed_seconds": round(elapsed, 3),
        "answer": answer,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=(
            ROOT
            / "dist"
            / "gtnh_unified_1p5b_v1"
            / "adapters"
            / "gtnh"
        ),
    )
    parser.add_argument(
        "--wiki-dir",
        type=Path,
        default=ROOT / "dist" / "gtnh_unified_1p5b_v1" / "knowledge",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    advisor = UnifiedGTNHAdvisor(
        base_model_dir=args.base_model,
        adapter_dir=args.adapter_dir,
        wiki_catalog_dir=args.wiki_dir,
        wiki_snapshot_path=[
            args.wiki_dir / "wiki_zh_snapshot.jsonl",
            args.wiki_dir / "wiki_snapshot.jsonl",
        ],
    )
    results = [
        evaluate_case(advisor, question, terms)
        for question, terms in DEFAULT_CASES
    ]
    payload = {
        "schema": "gtnh_unified_runtime_regression.v1",
        "passed": all(item["passed"] for item in results),
        "results": results,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

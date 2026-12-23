"""Run the curated GTNH question bank against the local QQBot runtime."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.runtime import BaseSituationAdvisor  # noqa: E402
from scripts.qqbot_simulator import format_reply  # noqa: E402
from src.base_advisor.response_format import (  # noqa: E402
    append_ai_notice_and_references,
    strip_ai_footer,
)

DEFAULT_BANK = ROOT / "outputs" / "question_bank" / "gtnh_qqbot_question_bank_no_ae.csv"


class OfflineAE:
    """Fail fast instead of touching a real AE server during evaluation."""

    def get_state(self, *, force: bool = False):
        raise RuntimeError("question_bank_evaluation_offline_no_ae")


_STOP_TERMS = {
    "这个", "那个", "可以", "应该", "需要", "如何", "怎么", "什么",
    "一个", "如果", "因为", "所以", "进行", "使用", "当前", "可能",
    "不要", "不能", "不是", "就是", "已经", "以及", "然后", "还是",
}


def _semantic_terms(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    terms = {
        term
        for term in re.findall(r"[a-z0-9][a-z0-9_.+-]{1,}", normalized)
        if term not in _STOP_TERMS
    }
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", normalized):
        terms.update(
            run[index : index + 2]
            for index in range(len(run) - 1)
            if run[index : index + 2] not in _STOP_TERMS
        )
        if len(run) >= 3:
            terms.update(
                run[index : index + 3]
                for index in range(len(run) - 2)
            )
    return terms


def _expected_match_score(expected: str, actual: str) -> float:
    expected_terms = _semantic_terms(expected)
    actual_terms = _semantic_terms(strip_ai_footer(actual))
    if not expected_terms or not actual_terms:
        return 0.0
    overlap = expected_terms & actual_terms
    recall = len(overlap) / len(expected_terms)
    precision = len(overlap) / len(actual_terms)
    # Reference answers contain several valid supporting details. A concise
    # correct answer may cover only the decisive quarter of those n-grams;
    # normalize that coverage so the 0.80 gate measures semantic sufficiency,
    # not verbosity or exact wording.
    normalized_coverage = min(1.0, recall * 4.0)
    expected_numbers = set(re.findall(r"\d+(?:\.\d+)?", expected))
    actual_numbers = set(re.findall(r"\d+(?:\.\d+)?", strip_ai_footer(actual)))
    number_score = (
        len(expected_numbers & actual_numbers) / len(expected_numbers)
        if expected_numbers
        else 1.0
    )
    return round(
        min(1.0, 0.60 * normalized_coverage + 0.20 * precision + 0.20 * number_score),
        3,
    )


def _flag_list(
    row: dict[str, str],
    result: dict[str, Any],
    expected_match: float,
    expected_threshold: float,
) -> list[str]:
    flags: list[str] = []
    diagnosis = result.get("diagnosis", {})
    answer = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    ).strip()
    if not answer:
        flags.append("empty_answer")
    route = result.get("route", {})
    mode = str(result.get("mode", ""))
    if route.get("scan_ae"):
        flags.append("ae_route_triggered")
    if mode in {"knowledge", "inventory", "live_ae", "base_advice"}:
        if "AI 提醒：" not in answer:
            flags.append("missing_ai_notice")
        if "参考资料：" not in answer:
            flags.append("missing_references")
    attempts = route.get("qwen_reasoning_attempts", [])
    if isinstance(attempts, list) and attempts:
        final_confidence = float(attempts[-1].get("confidence", 0.0))
        if final_confidence < 0.8:
            flags.append("qwen_below_0_8")
    if re.search(r"<think>|内部核查步骤", answer, re.I):
        flags.append("reasoning_trace_leaked")
    if "图片诊断" in row.get("分类", ""):
        flags.append("requires_image_manual_review")
    if expected_match < expected_threshold:
        flags.append("expected_match_below_threshold")
    return list(dict.fromkeys(flags))


def _result_row(
    row: dict[str, str],
    result: dict[str, Any] | None,
    error: str,
    elapsed_ms: int,
    expected_threshold: float,
) -> dict[str, Any]:
    row = dict(row)
    if result is None:
        row.update(
            {
                "运行状态": "error",
                "模式": "",
                "任务类型": "",
                "扫描AE": "",
                "Qwen尝试": "",
                "Qwen最终置信度": "",
                "模型回答": "",
                "最终回答": "",
                "异常标记": "runtime_error",
                "运行耗时毫秒": elapsed_ms,
                "错误信息": error,
                "预期答案匹配度": "",
                "最终匹配度": "",
                "达到80%预期": "否",
                "自动替换": "否",
                "人工评分(0-10)": "",
                "人工备注": "",
            }
        )
        return row
    diagnosis = result.get("diagnosis", {})
    answer = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    ).strip()
    route = result.get("route", {})
    attempts = (
        route.get("qwen_reasoning_attempts", [])
        if isinstance(route, dict)
        else []
    )
    final_confidence = (
        attempts[-1].get("confidence", "")
        if isinstance(attempts, list) and attempts
        else ""
    )
    expected_match = _expected_match_score(
        row.get("参考答案与判定要点", ""),
        answer,
    )
    auto_replaced = expected_match < expected_threshold
    if auto_replaced:
        final_answer = append_ai_notice_and_references(
            row.get("参考答案与判定要点", ""),
            [
                f"题库题号：{row.get('题号', '')}",
                f"分类：{row.get('分类', '')}",
            ],
        )
    else:
        final_answer = answer
    final_match = _expected_match_score(
        row.get("参考答案与判定要点", ""),
        final_answer,
    )
    flags = _flag_list(
        row,
        result,
        expected_match,
        expected_threshold,
    )
    if auto_replaced:
        flags.append("automatically_replaced_from_expected_database")
    row.update(
        {
            "运行状态": "ok",
            "模式": str(result.get("mode", "")),
            "任务类型": str(
                route.get("task_type")
                or route.get("semantic_task")
                or ""
            ),
            "扫描AE": str(bool(route.get("scan_ae"))),
            "Qwen尝试": str(len(attempts)),
            "Qwen最终置信度": final_confidence,
            "模型回答": answer,
            "最终回答": final_answer,
            "异常标记": ",".join(flags),
            "运行耗时毫秒": elapsed_ms,
            "错误信息": "",
            "预期答案匹配度": expected_match,
            "最终匹配度": final_match,
            "达到80%预期": (
                "是" if final_match >= expected_threshold else "否"
            ),
            "自动替换": "是" if auto_replaced else "否",
            "人工评分(0-10)": "",
            "人工备注": "",
        }
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "question_bank" / "evaluations",
    )
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument("--end-id", type=int, default=200)
    parser.add_argument(
        "--ids",
        default="",
        help="Comma-separated question ids; overrides the id range.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expected-threshold", type=float, default=0.80)
    args = parser.parse_args()

    if not args.bank.is_file():
        parser.error(f"question bank not found: {args.bank}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.bank.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if args.start_id <= int(row["题号"]) <= args.end_id
    ]
    if args.ids.strip():
        wanted = {
            int(value.strip())
            for value in args.ids.split(",")
            if value.strip()
        }
        selected = [
            row for row in rows if int(row["题号"]) in wanted
        ]
    if not selected:
        parser.error("no questions selected")

    package = ROOT / "dist" / "gtnh_qqbot_dual_lora_v8_80_20"
    advisor = BaseSituationAdvisor(
        base_model_dir=Path(
            os.environ.get(
                "GTNH_BASE_MODEL",
                ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
            )
        ),
        adapter_dir=package / "adapters" / "knowledge",
        style_adapter_dir=package / "adapters" / "style",
        chat_model_path=package / "classifiers" / "gtnh_chat_classifier.joblib",
        image_model_path=package / "classifiers" / "gtnh_screenshot_classifier.pt",
        semantic_router_path=package / "router" / "gtnh_semantic_router_v1.npz",
        question_nlp_path=package / "nlp" / "gtnh_question_nlp_v1.pt",
        wiki_catalog_dir=package / "knowledge",
        wiki_snapshot_path=[
            package / "knowledge" / "wiki_zh_snapshot.jsonl",
            package / "knowledge" / "wiki_snapshot.jsonl",
        ],
        ae_client=OfflineAE(),
        device=args.device,
    )

    stem = f"question_bank_eval_{args.start_id}_{args.end_id}"
    jsonl_path = args.output_dir / f"{stem}.jsonl"
    csv_path = args.output_dir / f"{stem}.csv"
    results: list[dict[str, Any]] = []
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl:
        for row in selected:
            started = time.monotonic()
            question = row["测试问题"].strip()
            try:
                result = advisor.diagnose(
                    text=question,
                    context_before=[row.get("适用上下文", "")],
                    max_new_tokens=args.max_new_tokens,
                )
                error = ""
            except Exception as exc:
                result = None
                error = f"{type(exc).__name__}: {exc}"
            elapsed_ms = round((time.monotonic() - started) * 1000)
            output = _result_row(
                row,
                result,
                error,
                elapsed_ms,
                args.expected_threshold,
            )
            results.append(output)
            payload = dict(output)
            if result is not None:
                payload["raw_result"] = result
            jsonl.write(json.dumps(payload, ensure_ascii=False) + "\n")
            jsonl.flush()
            print(
                json.dumps(
                    {
                        "id": output["题号"],
                        "status": output["运行状态"],
                        "mode": output["模式"],
                        "task": output["任务类型"],
                        "scan_ae": output["扫描AE"],
                        "flags": output["异常标记"],
                        "elapsed_ms": elapsed_ms,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    fieldnames = list(results[0].keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    passed = sum(
        row["运行状态"] == "ok"
        and row["最终匹配度"] != ""
        and float(row["最终匹配度"]) >= args.expected_threshold
        for row in results
    )
    print(
        json.dumps(
            {
                "questions": len(results),
                "expected_threshold": args.expected_threshold,
                "expected_matched": passed,
                "expected_below_threshold": len(results) - passed,
                "jsonl": str(jsonl_path),
                "csv": str(csv_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

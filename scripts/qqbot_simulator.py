"""CMD-driven QQBot simulator with group mention and private-message gating."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.base_advisor.response_format import (  # noqa: E402
    append_ai_notice_and_references,
    append_player_feedback,
    strip_player_feedback,
)
from src.base_advisor.unified_runtime import UnifiedGTNHAdvisor  # noqa: E402

FEEDBACK_LABELS = {
    1: "很差",
    2: "较差",
    3: "一般",
    4: "满意",
    5: "很好",
}

HELP = """命令：
  /group                 切换到群聊模式（仅 @机器人 回复）
  /private               切换到私聊模式（每条都回复）
  /feedback <1-5> [原因] 评价上一条机器人回答
  /help                  显示帮助
  /exit                  退出

群聊示例：
  @GTNHBot 基地下一步先做什么？

私聊示例：
  现在到 LuV 了，聚变下一步怎么接？
"""


def parse_feedback_command(raw: str) -> tuple[int, str] | None:
    match = re.fullmatch(
        r"/(?:feedback|评分|反馈)\s+([1-5])(?:\s+(.*))?",
        str(raw or "").strip(),
        flags=re.I,
    )
    if not match:
        return None
    return int(match.group(1)), str(match.group(2) or "").strip()


def append_feedback_jsonl(
    path: str | Path,
    record: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _format_reply_body(
    *,
    mode: str,
    result: dict[str, Any],
    image_path: Path | None,
    requirements: list[dict[str, Any]],
) -> str:
    diagnosis = result["diagnosis"]
    if isinstance(diagnosis, str):
        return diagnosis.strip()
    if result.get("route", {}).get("single_model"):
        return str(diagnosis.get("answer", "")).strip()
    if result.get("mode") == "casual":
        return str(diagnosis.get("answer", "")).strip()
    sources = diagnosis.get("sources", [])
    if not isinstance(sources, list):
        sources = []
    bottleneck = diagnosis.get("top_bottleneck", {})
    if isinstance(bottleneck, dict):
        sources.extend(bottleneck.get("evidence", []))
    if result.get("mode") == "inventory":
        ae = result.get("observation", {}).get("services", {}).get("ae_inventory", {})
        if isinstance(ae, dict) and ae.get("as_of"):
            sources.append(f"本轮 AE 只读快照：{ae['as_of']}")
        return append_ai_notice_and_references(
            str(diagnosis.get("answer", "")).strip(),
            [str(item) for item in sources],
        )
    if result.get("mode") == "knowledge":
        return append_ai_notice_and_references(
            str(diagnosis.get("answer", "")).strip(),
            [str(item) for item in sources],
        )

    diagnosis_block = diagnosis.get("diagnosis", {})
    summary = (
        diagnosis_block.get("summary", "")
        if isinstance(diagnosis_block, dict)
        else str(diagnosis_block)
    )
    action_block = diagnosis.get("priority_action", {})
    action = (
        action_block.get("action", "")
        if isinstance(action_block, dict)
        else str(action_block)
    )
    checks = diagnosis.get("next_checks", [])
    gaps = (
        action_block.get("material_gaps", [])
        if isinstance(action_block, dict)
        else []
    )
    services = result["observation"]["services"]
    server = result["observation"].get("server_status", {})
    machine = result["observation"].get("machine_status", {})
    explicit_no_ae = bool(result.get("route", {}).get("explicit_no_ae"))
    user_goal = str(result["observation"].get("user_goal", ""))
    power_issue = bool(
        re.search(r"(?:没电|停电|断电|跳电|不供电|没能量|电力中断)", user_goal)
    )
    lookup_rows = services["ae_inventory"].get("inventory_lookups", [])

    if lookup_rows and services["ae_inventory"].get("available"):
        lookup_lines = []
        for row in lookup_rows:
            query = str(row.get("query", ""))
            status = row.get("status")
            if status == "matched":
                unit = "mB" if row.get("unit") == "mB" else "个"
                available = row.get("available", 0)
                matches = row.get("matches", [])
                line = f"AE 里{query}目前一共 {available} {unit}。"
                if isinstance(matches, list) and len(matches) > 1:
                    details = "、".join(
                        f"{item.get('display_name', '未知')} {item.get('amount', 0)} {unit}"
                        for item in matches[:8]
                        if isinstance(item, dict)
                    )
                    if details:
                        line += f"明细：{details}。"
            elif status == "ambiguous":
                candidates = row.get("candidates", [])
                names = []
                for item in candidates[:8] if isinstance(candidates, list) else []:
                    if not isinstance(item, dict):
                        continue
                    item_unit = "mB" if item.get("unit") == "mB" else "个"
                    names.append(
                        f"{item.get('display_name', '未知')} "
                        f"{item.get('amount', 0)} {item_unit}"
                    )
                line = f"AE 里有多个“{query}”相关条目"
                if names:
                    line += "：" + "、".join(names)
                line += "。给我更精确的名称就能算出总量。"
            else:
                line = f"AE 里没有找到“{query}”。"
            lookup_lines.append(line)
        return "\n".join(lookup_lines)

    if explicit_no_ae:
        opening = "这次按你的要求没有读取 AE。"
    elif power_issue:
        opening = "先别补材料，按供电链路倒着查。"
        action = (
            "先确认发电机组还有输出，再看储电或缓冲是否见底、"
            "主线和变压器是否过载，最后排查最近启动的机器是否瞬间拉爆供电。"
        )
        checks = [
            "发电机组当前输出和燃料",
            "储电/LSC 电量是否还在回升",
            "主线路、变压器和机器能源仓是否有过载或断开",
            "AE 网络是否在独立供电",
        ]
    elif (
        services["ae_inventory"].get("called")
        and not services["ae_inventory"].get("available")
    ):
        opening = "AE 这次没刷新成功，我先按聊天里能看到的情况判断。"
    elif gaps and gaps[0].get("status") == "ambiguous":
        opening = (
            f"AE 里“{gaps[0].get('item')}”对应多个物品，暂时不能直接算缺口。"
            "最好给我精确中文名、注册名或 Meta。"
        )
    elif gaps and gaps[0].get("status") == "missing":
        opening = f"刚查了 AE，没有找到“{gaps[0].get('item')}”。"
    elif gaps:
        opening = (
            f"看了下实时库存，{gaps[0].get('item')} 当前缺 "
            f"{gaps[0].get('shortfall')} {gaps[0].get('unit')}。"
        )
    elif summary:
        opening = summary
    else:
        opening = "我看了下当前基地状态。"

    paragraphs = [opening]
    if action and action not in opening:
        paragraphs.append(action if explicit_no_ae else "建议：" + action)
    if checks:
        check_text = []
        for item in checks[:3]:
            if isinstance(item, dict):
                value = (
                    item.get("check")
                    or item.get("action")
                    or item.get("check_description")
                    or item.get("check_item")
                )
            else:
                value = item
            if value and str(value) not in {"补充材料需求", "补充信息"}:
                check_text.append(str(value))
        if check_text:
            prefix = (
                "想继续收窄的话，告诉我："
                if explicit_no_ae
                else "顺手再确认："
            )
            paragraphs.append(prefix + "；".join(check_text) + "。")

    context_notes = []
    if server.get("likely_server_issue"):
        context_notes.append("聊天里也像是服务器或运维有异常")
    if machine.get("available"):
        context_notes.append("截图识别可用，但只能确认是 GTNH 画面，不能代替机器控制器状态")
    if context_notes:
        paragraphs.append("另外，" + "；".join(context_notes) + "。")

    return append_ai_notice_and_references(
        "\n\n".join(paragraphs),
        [str(item) for item in sources] or ["本轮基地观测"],
    )


def format_reply(
    *,
    mode: str,
    result: dict[str, Any],
    image_path: Path | None,
    requirements: list[dict[str, Any]],
) -> str:
    body = _format_reply_body(
        mode=mode,
        result=result,
        image_path=image_path,
        requirements=requirements,
    )
    if result.get("route", {}).get("single_model"):
        return body
    return append_player_feedback(body)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("group", "private"), default="group")
    parser.add_argument("--bot-name", default="GTNHBot")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--server-id", default="local")
    parser.add_argument("--group-id", default="simulator")
    parser.add_argument("--user-id", default="simulator-user")
    parser.add_argument("--base-id", default="local:default")
    args = parser.parse_args()

    base_model_dir = Path(
        os.environ.get(
            "GTNH_BASE_MODEL",
            ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
        )
    )
    unified_adapter_value = os.environ.get(
        "GTNH_UNIFIED_ADAPTER",
        str(
            ROOT
            / "dist"
            / "gtnh_unified_1p5b_v1"
            / "adapters"
            / "gtnh"
        ),
    ).strip()
    unified_adapter_dir = Path(unified_adapter_value)
    if not unified_adapter_dir.is_dir():
        print(f"[启动失败] 单模型适配器不存在：{unified_adapter_dir}")
        return 2
    feedback_path = Path(
        os.environ.get(
            "GTNH_FEEDBACK_PATH",
            ROOT / "data" / "player_feedback.jsonl",
        )
    )
    wiki_catalog_dir = Path(
        os.environ.get(
            "GTNH_WIKI_CATALOG_DIR",
            ROOT / "dist" / "gtnh_unified_1p5b_v1" / "knowledge",
        )
    )
    wiki_snapshot_paths = [
        wiki_catalog_dir / "wiki_zh_snapshot.jsonl",
        wiki_catalog_dir / "wiki_snapshot.jsonl",
    ]
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=base_model_dir,
        adapter_dir=unified_adapter_dir,
        wiki_catalog_dir=wiki_catalog_dir,
        wiki_snapshot_path=wiki_snapshot_paths,
        device="cuda",
    )

    mode = args.mode
    image_path: Path | None = None
    requirements: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    last_turn: dict[str, Any] | None = None
    mention = re.compile(
        rf"^@{re.escape(args.bot_name)}(?:\s+|$)",
        re.IGNORECASE,
    )

    print("GTNH QQBot 本地模拟器")
    print(f"当前模式：{'群聊' if mode == 'group' else '私聊'}")
    print(HELP)

    while True:
        prompt = "[群聊] " if mode == "group" else "[私聊] "
        try:
            raw = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not raw:
            continue
        if raw == "/exit":
            print("已退出。")
            return 0
        if raw == "/help":
            print(HELP)
            continue
        if raw == "/group":
            mode = "group"
            print("已切换到群聊模式：普通消息忽略，只有 @{} 回复。".format(args.bot_name))
            continue
        if raw == "/private":
            mode = "private"
            print("已切换到私聊模式：每条消息都会回复。")
            continue
        if raw.startswith(("/feedback", "/评分", "/反馈")):
            parsed_feedback = parse_feedback_command(raw)
            if parsed_feedback is None:
                print("用法：/feedback <1-5> [可选原因]")
                continue
            if last_turn is None:
                print("还没有可评价的机器人回答。")
                continue
            score, comment = parsed_feedback
            result = last_turn["result"]
            route = result.get("route", {})
            diagnosis = result.get("diagnosis", {})
            synthesis = route.get("qwen_evidence_synthesis", {})
            synthesis_review = (
                synthesis.get("review", {})
                if isinstance(synthesis, dict)
                else {}
            )
            context_text = "\n".join(
                item["content"]
                for item in history[-6:]
                if item.get("role") == "user"
            )
            record = {
                "schema": "gtnh_player_feedback.v1",
                "created_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "score": score,
                "label": FEEDBACK_LABELS[score],
                "comment": comment,
                "question": last_turn["question"],
                "answer": strip_player_feedback(last_turn["answer"]),
                "mode": last_turn["mode"],
                "route": {
                    "task_type": route.get("task_type"),
                    "semantic_task": route.get("semantic_task"),
                    "scan_ae": route.get("scan_ae"),
                    "reasoning_backend": (
                        synthesis.get("backend")
                        if isinstance(synthesis, dict)
                        else None
                    ),
                    "instruction_compliance": (
                        synthesis_review.get("instruction_compliance")
                        if isinstance(synthesis_review, dict)
                        else None
                    ),
                    "instruction_issues": (
                        synthesis_review.get("instruction_issues", [])
                        if isinstance(synthesis_review, dict)
                        else []
                    ),
                },
                "sources": list(
                    dict.fromkeys(
                        str(item)
                        for item in (
                            diagnosis.get("sources", [])
                            if isinstance(diagnosis, dict)
                            else []
                        )
                    )
                ),
                "context_sha256": hashlib.sha256(
                    context_text.encode("utf-8")
                ).hexdigest(),
                "user_sha256": hashlib.sha256(
                    args.user_id.encode("utf-8")
                ).hexdigest(),
                "training_candidate": score >= 4,
                "training_role": (
                    "positive"
                    if score >= 4
                    else "negative"
                    if score <= 2
                    else "review"
                ),
                "negative_sample": score <= 2,
            }
            append_feedback_jsonl(feedback_path, record)
            print(
                f"已记录反馈：{score}/5（{FEEDBACK_LABELS[score]}）。"
                f"\n保存位置：{feedback_path}"
            )
            continue

        if mode == "group":
            match = mention.match(raw)
            if not match:
                print("[已忽略] 群聊消息未 @{}".format(args.bot_name))
                history.append({"role": "user", "content": raw})
                history = history[-12:]
                continue
            user_text = raw[match.end() :].strip()
            if not user_text:
                print("[已忽略] @{} 后没有消息内容".format(args.bot_name))
                continue
        else:
            user_text = raw

        try:
            result = advisor.diagnose(
                text=user_text,
                context_before=[
                    item["content"] for item in history if item["role"] == "user"
                ][-4:],
                image_path=image_path,
                requirements=requirements,
                max_new_tokens=args.max_new_tokens,
                conversation_history=history,
                casual_use_style=(mode == "group"),
                server_id=args.server_id,
                group_id=args.group_id if mode == "group" else "private",
                user_id=args.user_id,
                base_id=args.base_id,
            )
        except Exception as error:
            print(f"[模拟器错误] {type(error).__name__}: {error}")
            print("会话保持运行，可修改输入或输入 /exit 退出。")
            continue
        reply = format_reply(
            mode=mode,
            result=result,
            image_path=image_path,
            requirements=requirements,
        )
        print(reply)
        history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": reply},
            ]
        )
        history = history[-12:]
        last_turn = {
            "question": user_text,
            "answer": reply,
            "mode": mode,
            "result": result,
        }
        print()


if __name__ == "__main__":
    raise SystemExit(main())

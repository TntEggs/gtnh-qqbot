"""Deterministic candidate planning and output verification."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from src.base_advisor.question_nlp import asks_current_base_state


_POWER_ISSUE = re.compile(r"(?:没电|停电|断电|跳电|不供电|没能量|电力中断)")


class PlanningEngine:
    def generate(
        self,
        *,
        text: str,
        task_type: str,
        base_state: Mapping[str, Any],
        recipe_lookup: Mapping[str, Any] | None = None,
        explicit_no_ae: bool = False,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        ae = base_state.get("ae", {})
        gaps = ae.get("gaps", []) if isinstance(ae.get("gaps"), list) else []

        for index, gap in enumerate(gaps):
            if not isinstance(gap, Mapping):
                continue
            status = gap.get("status")
            if status not in {"insufficient", "missing", "ambiguous"}:
                continue
            candidates.append(
                {
                    "id": f"material_gap_{index}",
                    "action": str(
                        gap.get("action")
                        or f"处理 {gap.get('query', '材料')} 的库存缺口"
                    ),
                    "preconditions": [],
                    "required_items": [gap.get("query")] if gap.get("query") else [],
                    "required_machines": [],
                    "risks": ["先确认物品名称和当前库存快照是否过期"],
                    "evidence_ids": [f"ae:advice:{index}"],
                    "confidence": str(gap.get("confidence", "medium")),
                    "score": 90 if status in {"missing", "insufficient"} else 60,
                }
            )

        if _POWER_ISSUE.search(text):
            candidates.append(
                {
                    "id": "power_chain_check",
                    "action": (
                        "按发电输出、储电缓冲、主线/变压器、机器启动负载、"
                        "AE 独立供电的顺序排查"
                    ),
                    "preconditions": [
                        "发电机组当前输出和燃料",
                        "储电或缓冲是否见底",
                        "主线、变压器和机器能源仓是否过载",
                    ],
                    "required_items": [],
                    "required_machines": [],
                    "risks": [
                        "当前没有独立服务器功率和机器负载指标",
                        "不要在未确认容量前直接扩线或并机",
                    ],
                    "evidence_ids": ["state:power:unknown"],
                    "confidence": "medium",
                    "score": 85,
                }
            )

        if explicit_no_ae:
            if asks_current_base_state(text):
                candidates.append(
                    {
                        "id": "status_without_ae",
                        "action": (
                            "因此我无法确认当前库存、机器和供电状态；"
                            "仅凭这句话，也判断不了基地现在处于什么情况。"
                        ),
                        "preconditions": [
                            "一张机器界面或基地截图",
                            "当前主线阶段",
                            "最近最常缺料、停机或堵塞的一条产线",
                        ],
                        "required_items": [],
                        "required_machines": [],
                        "risks": [
                            "本轮明确不读取 AE，不能把未知库存说成正常或不足",
                            "不能只凭聊天推断机器和产线运行状态",
                        ],
                        "evidence_ids": [
                            "constraint:explicit_no_ae",
                            "state:data_sufficiency:unknown",
                        ],
                        "confidence": "high",
                        "score": 95,
                    }
                )
            else:
                candidates.append(
                    {
                        "id": "planning_without_ae",
                        "action": (
                            "库存未知时先别扩产；把现有生产链最慢的一环找出来，"
                            "优先补它的供电、原料缓冲和出料。"
                        ),
                        "preconditions": [
                            "当前主线阶段（例如 EV、IV 或 LuV）",
                            "最近最常缺料、跳电或堵塞的一条产线",
                            "关键机器与供电是否稳定",
                        ],
                        "required_items": [],
                        "required_machines": [],
                        "risks": [
                            "本轮明确不读取 AE，不能推断具体库存或材料缺口",
                            "状态不足时不能把通用更新日志当成基地下一步",
                        ],
                        "evidence_ids": [
                            "constraint:explicit_no_ae",
                            "state:data_sufficiency:limited",
                        ],
                        "confidence": "medium",
                        "score": 75,
                    }
                )

        if ae.get("called") and not ae.get("available"):
            candidates.append(
                {
                    "id": "restore_observation",
                    "action": "先恢复 AE 只读数据源，再判断库存和生产线瓶颈",
                    "preconditions": ["AE 只读连接已恢复"],
                    "required_items": [],
                    "required_machines": [],
                    "risks": ["AE 不可用时不能使用旧库存冒充实时状态"],
                    "evidence_ids": ["state:ae:unavailable"],
                    "confidence": "high",
                    "score": 80,
                }
            )

        knowledge = base_state.get("knowledge", {})
        items = knowledge.get("items", []) if isinstance(knowledge, Mapping) else []
        if (
            not explicit_no_ae
            and task_type in {"planning", "mechanics", "recipe", "mixed"}
        ):
            for index, item in enumerate(items[:3] if isinstance(items, list) else []):
                if not isinstance(item, Mapping):
                    continue
                evidence = item.get("facts", [])
                first = str(evidence[0])[:240] if evidence else str(item.get("heading", ""))
                if not first:
                    continue
                candidates.append(
                    {
                        "id": f"knowledge_{index}",
                        "action": first,
                        "preconditions": [],
                        "required_items": [],
                        "required_machines": [],
                        "risks": ["涉及具体版本数值时仍需 NEI 复核"],
                        "evidence_ids": [f"knowledge:{index}"],
                        "confidence": "medium",
                        "score": 40,
                    }
                )

        if not candidates:
            candidates.append(
                {
                    "id": "collect_state",
                    "action": "先补齐基地状态信息，再生成不会误导的下一步计划",
                    "preconditions": ["至少提供当前阶段或关键机器状态"],
                    "required_items": [],
                    "required_machines": [],
                    "risks": ["当前观测不足，无法验证更具体的方案"],
                    "evidence_ids": ["state:data_sufficiency:low"],
                    "confidence": "low",
                    "score": 10,
                }
            )

        candidates.sort(key=lambda item: (-item["score"], item["id"]))
        return candidates


class PlanVerifier:
    def verify(
        self,
        diagnosis: Mapping[str, Any],
        *,
        base_state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        issues: list[str] = []
        allowed_ids = {str(item.get("id")) for item in candidates}
        allowed_evidence_ids = {
            str(evidence_id)
            for item in candidates
            for evidence_id in item.get("evidence_ids", [])
        }
        diagnosis_block = diagnosis.get("diagnosis")
        priority = diagnosis.get("priority_action")
        if not isinstance(diagnosis_block, Mapping):
            issues.append("缺少 diagnosis 对象")
        if not isinstance(priority, Mapping) or not str(priority.get("action", "")).strip():
            issues.append("缺少可执行的 priority_action.action")

        selected = str(diagnosis.get("selected_plan_id", "")).strip()
        if selected and selected not in allowed_ids:
            issues.append(f"selected_plan_id 不在本轮候选中：{selected}")

        evidence = diagnosis.get("evidence_ids", [])
        if isinstance(evidence, list):
            for evidence_id in evidence:
                if str(evidence_id) not in allowed_evidence_ids:
                    issues.append(f"evidence_id 未命中本轮候选：{evidence_id}")

        ae = base_state.get("ae", {})
        if isinstance(priority, Mapping):
            gaps = priority.get("material_gaps", [])
            if (
                isinstance(gaps, list)
                and gaps
                and not bool(ae.get("available"))
            ):
                issues.append("AE 不可用时不得给出已核实的材料缺口")
        if (
            base_state.get("data_sufficiency") == "low"
            and not diagnosis.get("conditional_branches")
        ):
            issues.append("状态可信度低时必须提供 conditional_branches")

        return {
            "passed": not issues,
            "issues": issues,
            "allowed_plan_ids": sorted(allowed_ids),
            "allowed_evidence_ids": sorted(allowed_evidence_ids),
            "data_sufficiency": base_state.get("data_sufficiency", "low"),
            "requires_conditional_branch": (
                base_state.get("data_sufficiency") == "low"
            ),
        }

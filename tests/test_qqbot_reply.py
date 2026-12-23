from __future__ import annotations

from scripts.qqbot_simulator import format_reply


def _base_result(observation: dict) -> dict:
    return {
        "mode": "live_ae",
        "observation": observation,
        "parse_ok": True,
        "diagnosis": {
            "diagnosis": {"summary": "模型摘要"},
            "priority_action": {"action": "模型建议", "material_gaps": []},
            "next_checks": [],
        },
    }


def test_quantity_lookup_formats_live_stock_directly() -> None:
    result = _base_result(
        {
            "user_goal": "家里有多少铌",
            "services": {
                "ae_inventory": {
                    "available": True,
                    "inventory_lookups": [
                        {
                            "query": "铌",
                            "status": "matched",
                            "available": 128,
                            "unit": "item",
                            "matches": [
                                {
                                    "display_name": "铌粉",
                                    "amount": 128,
                                    "unit": "item",
                                }
                            ],
                        }
                    ],
                }
            },
        }
    )
    reply = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    )
    assert "AE 里铌目前一共 128 个" in reply
    assert "补充材料需求" not in reply


def test_power_issue_uses_power_checks_instead_of_material_request() -> None:
    result = _base_result(
        {
            "user_goal": "没电了怎么办",
            "services": {"ae_inventory": {"available": True}},
        }
    )
    result["diagnosis"]["next_checks"] = [
        {
            "check_item": "补充材料需求",
            "check_description": "补充材料需求",
        }
    ]
    reply = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    )
    assert "发电机组" in reply
    assert "储电" in reply
    assert "补充材料需求" not in reply


def test_explicit_no_ae_does_not_report_failure_or_request_ae_check() -> None:
    result = _base_result(
        {
            "user_goal": "不看AE，根据目前基地情况，下一步怎么发展",
            "services": {
                "ae_inventory": {
                    "called": False,
                    "available": False,
                    "reason": "not_required_by_question_route",
                }
            },
        }
    )
    result["route"] = {"explicit_no_ae": True}
    result["diagnosis"]["diagnosis"]["summary"] = (
        "这次没有读取库存，当前只能根据聊天信息判断。"
    )
    result["diagnosis"]["priority_action"]["action"] = (
        "先确认当前阶段和最近最常卡住的一条产线。"
    )
    reply = format_reply(
        mode="private",
        result=result,
        image_path=None,
        requirements=[],
    )
    assert "这次按你的要求没有读取 AE" in reply
    assert "AE 这次没刷新成功" not in reply
    assert "确认 AE" not in reply

from __future__ import annotations

from src.base_advisor.base_state import BaseStateService, RequestContext
from src.base_advisor.localization import LocalizationGlossary
from src.base_advisor.planning import PlanVerifier, PlanningEngine
from src.base_advisor.recipe_service import RecipeService
from src.base_advisor.task_router import TaskRouter


def test_task_router_distinguishes_inventory_planning_and_mixed() -> None:
    router = TaskRouter()
    inventory = router.route(
        "家里有多少铌",
        {
            "question_type": "subjective",
            "scan_ae": True,
            "confidence": 0.95,
        },
        inventory_queries=["铌"],
    )
    planning = router.route(
        "基地下一步做什么",
        {
            "question_type": "subjective",
            "scan_ae": True,
            "confidence": 0.9,
        },
    )
    mechanics = router.route(
        "放热壁炉并行多少",
        {
            "question_type": "objective",
            "scan_ae": False,
            "confidence": 0.9,
            "intent": "parallel",
        },
    )
    semantic_override = router.route(
        "仓库里的钛还剩多少",
        {
            "question_type": "objective",
            "scan_ae": False,
            "confidence": 0.95,
            "semantic_task": "inventory",
            "semantic_task_confidence": 0.93,
        },
        inventory_queries=["钛"],
    )
    mixed = router.route(
        "做灵宝还缺什么",
        {
            "question_type": "subjective",
            "scan_ae": True,
            "confidence": 0.94,
            "semantic_task": "mixed",
            "semantic_task_confidence": 0.91,
        },
        inventory_queries=["灵宝"],
    )
    corrected_recipe = router.route(
        "灵宝怎么做",
        {
            "question_type": "objective",
            "scan_ae": False,
            "confidence": 0.94,
            "intent": "recipe",
            "semantic_task": "mixed",
            "semantic_task_confidence": 0.42,
        },
    )
    process = router.route(
        "白中子烧太久了怎么办",
        {
            "question_type": "objective",
            "scan_ae": False,
            "confidence": 0.98,
            "semantic_task": "process",
            "semantic_task_confidence": 0.98,
        },
    )
    assert inventory.task_type == "inventory"
    assert inventory.intent_family == "inventory_query"
    assert planning.task_type == "planning"
    assert planning.intent_family == "base_advice"
    assert mechanics.task_type == "mechanics"
    assert mechanics.intent_family == "knowledge_fact"
    assert mechanics.knowledge_subtype == "mechanics"
    assert semantic_override.task_type == "inventory"
    assert semantic_override.requires_ae is True
    assert mixed.intent_family == "mixed"
    assert mixed.as_dict()["needs"]["recipe"] is True
    assert corrected_recipe.task_type == "recipe"
    assert corrected_recipe.intent_family == "knowledge_fact"
    assert process.task_type == "process"
    assert process.intent_family == "knowledge_fact"
    assert process.knowledge_subtype == "process"
    assert process.requires_ae is False


def test_base_state_is_explicit_about_unknown_sources() -> None:
    state = BaseStateService().build(
        {
            "observed_at": "2026-12-03T00:00:00+00:00",
            "services": {
                "ae_inventory": {
                    "called": True,
                    "available": True,
                    "refreshed": True,
                    "as_of": "2026-12-03T00:00:00+00:00",
                    "summary": {"counts": {"items": 3}},
                    "advice": {"advice": [], "crafting_capacity": {"free": 1}},
                },
                "chat_recognition": {"called": True, "available": True},
                "image_recognition": {"called": False, "available": False},
            },
            "static_constraints": {"knowledge_lookup": []},
        },
        RequestContext(
            server_id="server-a",
            group_id="group-1",
            user_id="user-1",
            base_id="server-a:base-1",
        ),
    )
    assert state["context"]["base_id"] == "server-a:base-1"
    assert state["ae"]["called"] is True
    assert state["ae"]["available"] is True
    assert state["power"]["generation_eu_t"] is None
    assert state["progression"]["power_tier"] == "unknown"
    assert "quest_progress" in state["missing_sources"]


def test_planning_and_verifier_use_candidate_evidence() -> None:
    state = {
        "data_sufficiency": "medium",
        "ae": {
            "called": True,
            "available": True,
            "gaps": [],
        },
        "knowledge": {"items": []},
    }
    candidates = PlanningEngine().generate(
        text="没电了怎么办",
        task_type="planning",
        base_state=state,
    )
    assert candidates[0]["id"] == "power_chain_check"
    diagnosis = {
        "diagnosis": {"summary": "检查供电"},
        "priority_action": {"action": candidates[0]["action"]},
        "selected_plan_id": candidates[0]["id"],
        "evidence_ids": candidates[0]["evidence_ids"],
    }
    result = PlanVerifier().verify(
        diagnosis,
        base_state=state,
        candidates=candidates,
    )
    assert result["passed"] is True


def test_no_ae_planning_skips_unrelated_knowledge_candidates() -> None:
    state = {
        "data_sufficiency": "low",
        "ae": {
            "called": False,
            "available": False,
            "gaps": [],
        },
        "knowledge": {
            "items": [
                {
                    "heading": "2.9.0 更新",
                    "facts": ["GuideNH 更新日志"],
                }
            ]
        },
    }
    candidates = PlanningEngine().generate(
        text="不看AE，根据目前基地情况，下一步怎么发展",
        task_type="planning",
        base_state=state,
        explicit_no_ae=True,
    )
    assert candidates[0]["id"] == "planning_without_ae"
    assert all(item["id"] != "knowledge_0" for item in candidates)
    assert "库存未知时先别扩产" in candidates[0]["action"]


def test_no_ae_status_question_admits_unknown_state() -> None:
    state = {
        "data_sufficiency": "low",
        "ae": {
            "called": False,
            "available": False,
            "gaps": [],
        },
        "knowledge": {
            "items": [
                {
                    "heading": "2.9.0 更新",
                    "facts": ["GuideNH 更新日志"],
                }
            ]
        },
    }
    candidates = PlanningEngine().generate(
        text="不用读取AE，目前基地情况如何",
        task_type="planning",
        base_state=state,
        explicit_no_ae=True,
    )
    assert candidates[0]["id"] == "status_without_ae"
    assert "无法确认当前库存、机器和供电状态" in candidates[0]["action"]
    assert all(item["id"] != "knowledge_0" for item in candidates)


def test_failed_live_ae_prioritizes_reconnect_over_static_guides() -> None:
    state = {
        "data_sufficiency": "medium",
        "ae": {
            "called": True,
            "available": False,
            "gaps": [],
        },
        "knowledge": {
            "items": [
                {
                    "heading": "2.9.0 更新",
                    "facts": ["GuideNH 更新日志"],
                }
            ]
        },
    }
    candidates = PlanningEngine().generate(
        text="AE又断了",
        task_type="planning",
        base_state=state,
    )
    assert candidates[0]["id"] == "restore_observation"
    assert candidates[0]["preconditions"] == ["AE 只读连接已恢复"]


def test_recipe_service_rejects_unknown_quantity_expansion() -> None:
    service = RecipeService(
        [
            {
                "id": "ichorium",
                "names": ["灵宝"],
                "answer": "使用奥术工作台制作。",
                "answers": {},
                "source": "test",
            }
        ],
        None,
    )
    lookup = service.lookup("灵宝怎么做")
    assert lookup.status == "matched"
    assert lookup.title == "ichorium"
    expansion = service.expand_requirements("灵宝", 4)
    assert expansion["status"] == "unavailable"
    assert "NEI" in expansion["reason"]


def test_localization_glossary_expands_chinese_and_english_entities(tmp_path) -> None:
    path = tmp_path / "localization.jsonl"
    path.write_text(
        '{"en":"Spinmatron-2737","zh":"离心中枢-2737"}\n'
        '{"en":"Dimensionally Transcendent Plasma Forge","zh":"超维度等离子锻炉"}\n',
        encoding="utf-8",
    )
    glossary = LocalizationGlossary(path)
    assert "Spinmatron-2737" in glossary.expand("离心中枢")
    assert "超维度等离子锻炉" in glossary.expand("DTPF")

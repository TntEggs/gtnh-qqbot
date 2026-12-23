from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.base_advisor.question_nlp import QuestionNLP
from src.base_advisor.runtime import BaseSituationAdvisor


class _FakeAE:
    def __init__(self) -> None:
        self.snapshot_calls = 0
        self.advice_calls = 0

    def snapshot(self, *, refresh: bool):
        assert refresh is True
        self.snapshot_calls += 1
        return SimpleNamespace(
            fetched_at="2026-12-02T12:00:00+00:00",
            summary_dict=lambda: {
                "counts": {"items": 3},
                "crafting_capacity": {"total": 1, "busy": 0},
            },
        )

    def advise(self, requirements, *, refresh: bool):
        assert refresh is False
        self.advice_calls += 1
        return {"summary": "ok", "advice": []}

    def lookup(self, query, *, refresh: bool):
        assert refresh is False
        return {
            "query": query,
            "status": "matched",
            "available": 777,
            "unit": "item",
            "matches": [
                {
                    "display_name": "铌粉",
                    "amount": 777,
                    "unit": "item",
                }
            ],
        }

    def extract_entity_mentions(self, text, *, refresh: bool):
        assert refresh is False
        return ["银"] if "银" in text else []


def test_observe_refreshes_both_projects_and_skips_detail_service() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.ae_service = _FakeAE()
    advisor._chat = lambda text, context: {
        "label": "gtnh_server_issue",
        "server_issue_probability": 0.91,
    }
    advisor._image = lambda path: {"label": "minecraft_other"}

    observation = advisor.observe(
        text="基地老是跳电",
        context_before=("矿物线开着",),
        image_path="base.png",
        requirements=[{"query": "氖", "required": 1000, "unit": "mB"}],
    )
    payload = observation.as_dict()

    assert advisor.ae_service.snapshot_calls == 1
    assert advisor.ae_service.advice_calls == 1
    assert payload["services"]["ae_inventory"]["refreshed"] is True
    assert payload["services"]["chat_recognition"]["called"] is True
    assert payload["services"]["image_recognition"]["called"] is True
    assert payload["services"]["gtnh_detail"] == {
        "called": False,
        "mode": "static_versioned_knowledge",
    }
    assert json.loads(observation.prompt.split("\n", 2)[2]) == payload


def test_observe_marks_ae_failure_without_reusing_old_state() -> None:
    class _FailingAE:
        def snapshot(self, *, refresh: bool):
            assert refresh is True
            raise RuntimeError("offline")

    advisor = object.__new__(BaseSituationAdvisor)
    advisor.ae_service = _FailingAE()
    advisor._chat = lambda text, context: {
        "label": "daily_chat",
        "server_issue_probability": 0.04,
    }

    payload = advisor.observe(text="看看基地").as_dict()
    assert payload["services"]["ae_inventory"]["available"] is False
    assert payload["services"]["ae_inventory"]["refreshed"] is False
    assert payload["services"]["chat_recognition"]["called"] is True


def test_observe_attaches_inventory_quantity_lookups() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.ae_service = _FakeAE()
    advisor._chat = lambda text, context: {
        "label": "gtnh_server_issue",
        "server_issue_probability": 0.8,
    }
    observation = advisor.observe(
        text="家里有多少铌",
        inventory_queries=["铌"],
    )
    ae_state = observation.as_dict()["services"]["ae_inventory"]
    assert ae_state["inventory_queries"] == ["铌"]
    assert ae_state["inventory_lookups"][0]["available"] == 777


def test_observe_infers_inventory_entity_from_natural_phrasing() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.ae_service = _FakeAE()
    advisor._chat = lambda text, context: {
        "label": "gtnh_server_issue",
        "server_issue_probability": 0.8,
    }
    observation = advisor.observe(
        text="仓库那个银子还囤着多少",
        infer_inventory_entities=True,
    )
    ae_state = observation.as_dict()["services"]["ae_inventory"]
    assert ae_state["inventory_queries"] == ["银"]
    assert ae_state["inventory_lookups"][0]["available"] == 777


def test_json_parser_accepts_fenced_response() -> None:
    value = BaseSituationAdvisor._parse_json('```json\n{"diagnosis": {"summary": "ok"}}\n```')
    assert value == {"diagnosis": {"summary": "ok"}}


def test_explicit_no_ae_route_and_observe_never_touch_ae() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.semantic_routing = True
    route = advisor._semantic_route(
        "不看AE，根据目前基地情况，下一步怎么发展"
    )
    assert route["route"] == "planning_without_ae"
    assert route["explicit_no_ae"] is True
    assert route["scan_ae"] is False

    status_route = advisor._semantic_route(
        "不用读取AE，目前基地情况如何"
    )
    assert status_route["route"] == "planning_without_ae"
    assert status_route["explicit_no_ae"] is True
    assert status_route["scan_ae"] is False

    short_no_ae_route = advisor._semantic_route(
        "不读AE，评估当前基地情况"
    )
    assert short_no_ae_route["route"] == "planning_without_ae"
    assert short_no_ae_route["explicit_no_ae"] is True
    assert short_no_ae_route["scan_ae"] is False

    advisor.ae_service = _FakeAE()
    advisor._chat = lambda text, context: {
        "label": "daily_chat",
        "server_issue_probability": 0.04,
    }
    observation = advisor.observe(
        text="不看AE，根据目前基地情况，下一步怎么发展",
        scan_ae=False,
    ).as_dict()
    assert advisor.ae_service.snapshot_calls == 0
    assert advisor.ae_service.advice_calls == 0
    assert observation["services"]["ae_inventory"]["called"] is False


def test_diagnose_passes_explicit_no_ae_to_observation() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.semantic_routing = True
    advisor._extract_inventory_queries = lambda text: []
    advisor._known_entity_in_text = lambda text: None
    advisor._looks_like_inventory_query = lambda text: False
    fake_task = SimpleNamespace(
        task_type="planning",
        confidence=1.0,
        requires_recipe=False,
        as_dict=lambda: {
            "requires_ae": True,
            "needs": {"ae_inventory": True},
        },
    )
    advisor.task_router = SimpleNamespace(route=lambda *args: fake_task)
    advisor.question_nlp = SimpleNamespace(
        purpose_for_label=lambda label: "",
        prompt_for_label=lambda label, confidence: "",
    )

    class _StopAfterObserve(RuntimeError):
        pass

    observed: dict[str, object] = {}

    def _observe(**kwargs):
        observed.update(kwargs)
        raise _StopAfterObserve

    advisor.observe = _observe
    with pytest.raises(_StopAfterObserve):
        advisor.diagnose(
            text="不看AE，根据目前基地情况，下一步怎么发展"
        )
    assert observed["scan_ae"] is False
    assert observed["include_static_knowledge"] is False


def test_topic_gate_overrides_small_nlp_false_casual() -> None:
    root = Path(__file__).resolve().parents[1]
    advisor = object.__new__(BaseSituationAdvisor)
    advisor.semantic_routing = True
    advisor.question_nlp = QuestionNLP(
        root / "models" / "gtnh_question_nlp_v1.pt"
    )
    advisor._looks_like_stage_knowledge_question = lambda text: False
    advisor._looks_like_structure_question = lambda text: False
    advisor._extract_inventory_queries = lambda text: []
    advisor._lookup_quick_fact = lambda text: None
    advisor._chat = lambda text, context: {
        "server_issue_probability": 0.2,
    }

    gtnh_route = advisor._semantic_route("AE又断了")
    assert gtnh_route["domain"] == "gtnh"
    assert gtnh_route["route"] == "live_ae"
    assert gtnh_route["classifier_source"] in {
        "small_nlp+topic_gate",
        "topic_gate",
        "explicit_status_rule",
        "semantic_fusion",
    }

    casual_route = advisor._semantic_route("晚饭吃什么")
    assert casual_route["domain"] == "casual"
    assert casual_route["route"] == "casual_chat"

    access_route = advisor._semantic_route(
        "评估当前基地情况，别访问仓库"
    )
    assert access_route["explicit_no_ae"] is True
    assert access_route["scan_ae"] is False
    assert access_route["access_policy"] == "no_access_ae"
    assert access_route["access_decision_source"] == "rule+model"


def test_live_ae_gap_is_attached_deterministically() -> None:
    diagnosis = {
        "diagnosis": {},
        "top_bottleneck": {},
        "priority_action": {"material_gaps": []},
        "next_checks": [],
        "do_not_do": [],
    }
    observation = {
        "services": {
            "ae_inventory": {
                "refreshed": True,
                "as_of": "2026-12-02T12:00:00+00:00",
                "advice": {
                    "advice": [
                        {
                            "query": "氖",
                            "status": "insufficient",
                            "available": 20,
                            "required": 100,
                            "unit": "mB",
                            "shortfall": 80,
                            "craftable": False,
                        }
                    ]
                },
            },
            "chat_recognition": {"called": True},
            "image_recognition": {"called": False},
        }
    }
    enriched = BaseSituationAdvisor._attach_live_evidence(diagnosis, observation)
    assert enriched["priority_action"]["material_gaps"] == [
        {
            "item": "氖",
            "status": "insufficient",
            "available": 20,
            "required": 100,
            "unit": "mB",
            "shortfall": 80,
            "craftable": False,
            "source": "live_ae_inventory",
        }
    ]
    assert enriched["priority_action"]["runtime_validation"]["gtnh_detail_called"] is False


def test_unavailable_live_ae_does_not_attach_static_guides() -> None:
    diagnosis = {
        "diagnosis": {"summary": "检查 AE"},
        "priority_action": {"action": "恢复 AE"},
        "next_checks": [],
    }
    observation = {
        "user_goal": "AE又断了",
        "services": {
            "ae_inventory": {
                "called": True,
                "available": False,
            },
            "chat_recognition": {"called": True},
            "image_recognition": {"called": False},
        },
        "static_constraints": {
            "knowledge_lookup": [
                {
                    "heading": "2.9.0 更新",
                    "facts": ["GuideNH 更新日志"],
                }
            ]
        },
    }
    enriched = BaseSituationAdvisor._attach_live_evidence(
        diagnosis,
        observation,
    )
    assert "static_guidance" not in enriched

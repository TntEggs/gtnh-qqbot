from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.base_advisor.router import route_question
from src.base_advisor.question_nlp import QuestionNLP
from src.base_advisor.runtime import BaseSituationAdvisor
from src.base_advisor.task_router import TaskRouter
from src.base_advisor.wiki import WikiEvidence
from src.base_advisor.wiki_snapshot import WikiSnapshotStore

ROOT = Path(__file__).resolve().parents[1]


def test_exact_machine_question_skips_ae_scan() -> None:
    route = route_question("放热壁炉并行多少？")
    assert route["scan_ae"] is False
    assert route["question_type"] == "objective"
    assert route["route"] == "knowledge"


def test_endothermic_and_carbon_nanite_questions_are_objective() -> None:
    assert route_question("吸热冰箱要什么方块？")["scan_ae"] is False
    carbon = route_question("碳纳米蜂群要什么电压？")
    assert carbon["scan_ae"] is False
    assert carbon["question_type"] == "objective"
    assert route_question("钛怎么来？")["scan_ae"] is False


def test_personal_stock_question_requires_ae_scan() -> None:
    first = route_question("AE里氖还有多少，够不够？")
    second = route_question("基地产线下一步先做什么？")
    assert first["scan_ae"] is True
    assert first["question_type"] == "subjective"
    assert second["scan_ae"] is True
    assert second["question_type"] == "subjective"
    missing_niobium = route_question("目前基地缺铌的话怎么解决？")
    assert missing_niobium["scan_ae"] is True
    assert missing_niobium["question_type"] == "subjective"


def test_inventory_quantity_question_extracts_item_name() -> None:
    advisor = object.__new__(BaseSituationAdvisor)
    advisor._quick_facts = [{"names": ["钛", "Titanium"]}]
    advisor.semantic_routing = True
    advisor.task_router = TaskRouter()
    advisor.question_nlp = QuestionNLP(None)
    assert advisor._extract_inventory_queries("家里有多少铌") == ["铌"]
    assert advisor._extract_inventory_queries("AE里氖还有多少，够不够？") == ["氖"]
    assert advisor._extract_inventory_queries("家里有多少铌和氖") == ["铌", "氖"]
    assert advisor._extract_inventory_queries("现在AE里有没有铌") == ["铌"]
    assert advisor._extract_inventory_queries("钛还剩多少") == ["钛"]
    assert advisor._extract_inventory_queries("AE里还剩多少钇") == ["钇"]
    assert advisor._extract_inventory_queries("库存银有多少") == ["银"]
    assert advisor._extract_inventory_queries("AE库存银有多少") == ["银"]
    assert advisor._extract_inventory_queries("存储的金有多少") == ["金"]
    assert advisor._extract_inventory_queries("存了多少金") == ["金"]
    assert advisor._looks_like_inventory_query("仓库那个银子还囤着多少")
    assert advisor._looks_like_inventory_query("存了多少金")
    assert not advisor._looks_like_inventory_query("基地下一步需要多少电")
    assert advisor._looks_like_structure_question("部件装配线有多少装配线外壳")
    assert advisor._looks_like_structure_question("1台部件装配线需要多少外壳")
    assert not advisor._looks_like_structure_question("AE里有多少机械方块")
    assert advisor._known_entity_in_text("仓库里的钛还剩多少") == "钛"
    process_route = advisor._semantic_route("白中子烧太久了怎么办")
    assert process_route["scan_ae"] is False
    assert process_route["question_type"] == "objective"
    assert process_route["route"] == "knowledge"
    assert process_route["semantic_task"] == "process"
    route = advisor._semantic_route("家里有多少钛")
    assert route["scan_ae"] is True
    assert route["question_type"] == "subjective"
    assert route["inventory_queries"] == ["钛"]


def test_knowledge_answer_does_not_scan_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor.diagnose(text="放热壁炉并行多少？")

    assert result["mode"] == "knowledge"
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert result["observation"]["services"]["gtnh_detail"]["called"] is False
    assert "256" in result["diagnosis"]["answer"]
    assert "512" in result["diagnosis"]["answer"]


def test_online_wiki_is_checked_before_local_fact(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    base_dir.mkdir()
    adapter_dir.mkdir()

    class _OnlineWiki:
        def fetch_article(self, url, *, query, title):
            return (
                WikiEvidence(
                    query=query,
                    title="Electric Blast Furnace",
                    url=url,
                    excerpt=(
                        "The EBF uses heating coils for heat and energy hatches "
                        "for voltage. Two energy hatches allow one tier skip."
                    ),
                    source="https://wiki.gtnewhorizons.com",
                ),
                None,
            )

        def search(self, query):
            return None, None

    class _OnlineAdvisor(BaseSituationAdvisor):
        def _lora_knowledge_answer(
            self,
            query: str,
            max_new_tokens: int = 192,
            purpose_prompt: str | None = None,
            sample: bool = False,
            evidence: str | None = None,
            use_adapter: bool = True,
        ) -> str:
            assert "本轮已核对证据" in str(purpose_prompt)
            assert "Electric Blast Furnace" in evidence
            return (
                "EBF 先用两个同级能源仓完成升压，再同时满足线圈炉温、"
                "气体、维护和持续供电。"
            )

    advisor = _OnlineAdvisor(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        chat_model_path=tmp_path / "missing-chat",
        image_model_path=tmp_path / "missing-image",
        device="cpu",
        semantic_routing=False,
        wiki_client=_OnlineWiki(),
    )
    result = advisor._answer_from_knowledge(
        "EBF 两仓升压怎么运行 EV 配方",
        {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
            "semantic_task": "mechanics",
            "task_type": "mechanics",
        },
    )

    assert result["route"]["online_wiki_first"]["hit"] is True
    assert "两个同级能源仓" in result["diagnosis"]["answer"]
    assert result["diagnosis"]["sources"][0].startswith(
        ("https://wiki.gtnewhorizons.com/", "https://gtnh.huijiwiki.com/")
    )


def test_titanium_question_uses_local_fact_without_wiki() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor.diagnose(text="钛怎么来？")
    answer = result["diagnosis"]["answer"]

    assert result["mode"] == "knowledge"
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "钛铁矿" in answer
    assert "真空冷冻机" in answer


def test_ebf_process_questions_use_specific_fast_facts_without_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )

    for text in ("高炉烧东西太慢怎么办", "EBF烧太慢怎么办"):
        route = advisor._semantic_route(text)
        result = advisor.diagnose(text=text)
        answer = result["diagnosis"]["answer"]

        assert route["route"] == "knowledge"
        assert route["semantic_task"] == "process"
        assert route["scan_ae"] is False
        assert route["local_knowledge_hit"] is True
        assert route["question_frame"]["schema"] == "qwen_question_frame.v1"
        assert route["question_frame"]["all_clauses_must_be_read"] is True
        assert result["mode"] == "knowledge"
        assert result["route"]["task_type"] == "process"
        assert result["route"]["wiki_consultation"]["attempted"] is True
        assert result["route"]["hallucination_guard"]["wiki_consulted"] is True
        assert result["route"]["hallucination_guard"]["verified_sources"]
        assert result["observation"]["services"]["ae_inventory"]["called"] is False
        assert "Minecraft 原版高炉" in answer
        assert "GTNH 工业高炉（EBF）" in answer
        assert "供电稳定" in answer
        assert "维护仓" in answer
        assert "超频" in answer
        assert "炉温" in answer
        assert "物理并行" in answer
        assert "炽焱高炉" in answer
        assert "这个我暂时没找到可靠数据" not in answer


def test_no_ae_constraint_does_not_replace_a_knowledge_question() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    text = (
        "EBF炉温已经够了，为什么产能上不去？"
        "顺便说明先升供电还是换线圈，不要看AE。"
    )
    route = advisor._semantic_route(text)
    result = advisor.diagnose(text=text)
    answer = result["diagnosis"]["answer"]

    assert route["scan_ae"] is False
    assert route["route"] == "knowledge"
    assert route["semantic_task"] == "process"
    assert route["explicit_no_ae"] is True
    assert result["mode"] == "knowledge"
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "供电" in answer
    assert "线圈" in answer
    assert "这次按你的要求没有读取 AE" not in answer


def test_ebf_parameter_calculation_is_deterministic_without_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    result = advisor.diagnose(
        text="EBF白铜MV烧铝的配方用ZPM+硅岩合金线圈速度"
    )
    answer = result["diagnosis"]["answer"]

    assert result["mode"] == "knowledge"
    assert result["route"]["scan_ae"] is False
    assert result["route"]["semantic_task"] == "process"
    assert result["route"]["deterministic_calculator"] == {
        "name": "ebf_overclock",
        "used": True,
        "missing": [],
    }
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert result["route"]["online_wiki_first"]["attempted"] is True
    assert result["route"]["wiki_consultation"]["attempted"] is True
    assert "0.11719 秒" in answer
    assert "4 次完美超频" in answer
    assert "81521.103 EU/t" in answer


def test_every_factual_answer_consults_wiki_before_calculator(tmp_path: Path) -> None:
    class _UnavailableWiki:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_article(self, url, *, query, title):
            self.calls += 1
            return None, f"Wiki unavailable for {title}"

        def search(self, query):
            return None, None

    wiki = _UnavailableWiki()
    advisor = BaseSituationAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        chat_model_path=tmp_path / "missing-chat",
        image_model_path=tmp_path / "missing-image",
        device="cpu",
        semantic_routing=True,
        wiki_client=wiki,
    )
    result = advisor.diagnose(
        text="EBF白铜MV烧铝的配方用ZPM+硅岩合金线圈速度"
    )

    assert wiki.calls >= 1
    assert result["route"]["wiki_consultation"]["attempted"] is True
    assert result["route"]["online_wiki_first"]["attempted"] is True
    assert result["route"]["deterministic_calculator"]["used"] is True
    assert "0.11719 秒" in result["diagnosis"]["answer"]


def test_complete_question_gate_does_not_let_partial_nlp_drop_second_intent() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    partial_process_route = {
        "scan_ae": False,
        "question_type": "objective",
        "route": "knowledge",
        "semantic_task": "process",
        "semantic_task_confidence": 0.91,
        "intent_family": "knowledge_fact",
    }
    mixed = advisor._reconcile_complete_question_route(
        "高炉烧东西太慢，AE里还剩多少钛",
        partial_process_route,
    )

    assert mixed["scan_ae"] is True
    assert mixed["semantic_task"] == "mixed"
    assert mixed["inventory_queries"] == ["钛"]
    assert mixed["classifier_source"] == "complete_question_gate"
    assert mixed["complete_question_gate"]["applied"] is True

    partial_casual_route = {
        "scan_ae": False,
        "question_type": "casual",
        "route": "casual_chat",
        "semantic_task": "casual",
        "semantic_task_confidence": 0.88,
        "intent_family": "casual_chat",
    }
    process = advisor._reconcile_complete_question_route(
        "高炉烧东西太慢怎么办",
        partial_casual_route,
    )
    assert process["scan_ae"] is False
    assert process["route"] == "knowledge"
    assert process["semantic_task"] == "process"


def test_quick_fact_uses_longest_entity_and_process_does_not_preempt_live_context() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )

    white = advisor._lookup_quick_fact("白中子高炉烧太慢怎么办")
    assert white is not None
    assert white["id"] == "white_neutronium_processing"
    comparison = advisor._lookup_quick_fact(
        "大冰箱和吸热冰箱哪个更适合扩产能"
    )
    assert comparison is not None
    assert comparison["id"] == "generic_freezer_process_speed"

    mixed = advisor._semantic_route("EBF烧太慢，基地下一步怎么办")
    assert mixed["semantic_task"] == "mixed"
    assert mixed["scan_ae"] is True

    inventory = advisor._semantic_route("EBF烧太慢，AE里还有多少升级材料")
    assert inventory["semantic_task"] == "mixed"
    assert inventory["scan_ae"] is True
    assert inventory["inventory_queries"]


def test_low_weight_small_nlp_cannot_override_complete_question_frame() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )

    class _ConflictingNLP:
        available = True

        @staticmethod
        def classify(text):
            return SimpleNamespace(
                domain="gtnh",
                domain_confidence=0.99,
                label="planning",
                confidence=0.99,
            )

        @staticmethod
        def classify_access(text):
            return {
                "available": True,
                "policy": "access_ae",
                "confidence": 0.99,
            }

        @staticmethod
        def purpose_for_label(label):
            return label

        @staticmethod
        def prompt_for_label(label, confidence, **kwargs):
            return label

    advisor.question_nlp = _ConflictingNLP()
    text = "比较这两个候选方案，先解释区别，不要做基地规划。"
    route = advisor._semantic_route(text)

    assert route["route"] == "knowledge"
    assert route["scan_ae"] is False
    assert route["semantic_task"] == "mechanics"
    assert route["classifier_source"] == "semantic_fusion"
    assert route["semantic_fusion"]["small_nlp"] == 0.1
    assert route["semantic_fusion"]["question_frame"] == 0.45
    assert route["semantic_fusion"]["selected_task"] == "mechanics"
    assert route["semantic_fusion"]["small_nlp_label"] == "planning"


def test_freezer_acceleration_uses_chinese_process_knowledge_and_route_trace() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    cases = {
        "怎么给冰箱加速": "generic_freezer_process_speed",
        "怎么让冰箱更快": "generic_freezer_process_speed",
        "大冰箱怎么提速": "vacuum_freezer_process_speed",
        "吸热冰箱怎么加速": "endothermic_fridge_parallel",
    }

    for text, fact_id in cases.items():
        fact = advisor._lookup_quick_fact(text)
        assert fact is not None
        assert fact["id"] == fact_id

        result = advisor.diagnose(text=text)
        answer = result["diagnosis"]["answer"]
        route = result["route"]

        assert result["mode"] == "knowledge"
        assert route["task_type"] == "process"
        assert route["scan_ae"] is False
        assert result["observation"]["services"]["ae_inventory"]["called"] is False
        assert "The Endothermic Fridge" not in answer
        assert "超频" in answer
        assert "真空冷冻机" in answer or "吸热冰箱" in answer

        trace = route["decision_trace"]
        steps = {item["step"]: item for item in trace["steps"]}
        assert trace["schema"] == "gtnh_route_trace.v1"
        assert steps["entity_resolution"]["result"]["id"] == fact_id
        assert steps["intent_resolution"]["result"] == "process"
        assert steps["realtime_gate"]["result"] == "not_required"
        assert steps["evidence_priority"]["result"] == "local_quick_fact"
        assert trace["output_policy"] == {
            "language": "zh-CN",
            "show_internal_trace": False,
            "prefer_action_before_machine_overview": True,
        }


def test_common_alias_process_questions_return_chinese_actionable_answers() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    cases = {
        "部装烧太慢怎么办": (
            "component_assembly_line_process_speed",
            ("部件外壳", "64", "超频"),
            "The Component Assembly Line",
        ),
        "DTPF加工太慢怎么办": (
            "dtpf_process_speed",
            ("线圈", "催化剂", "50%"),
            "The DTPF",
        ),
    }

    for text, (fact_id, required_terms, english_intro) in cases.items():
        result = advisor.diagnose(text=text)
        answer = result["diagnosis"]["answer"]
        route = result["route"]

        assert result["mode"] == "knowledge"
        assert route["task_type"] == "process"
        assert route["scan_ae"] is False
        assert route["decision_trace"]["steps"][0]["result"]["id"] == fact_id
        assert all(term in answer for term in required_terms)
        assert english_intro not in answer


def test_purification_water_line_is_knowledge_without_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )

    route = advisor._semantic_route("净化水线")
    result = advisor.diagnose(text="净化水线")
    answer = result["diagnosis"]["answer"]

    assert route["route"] == "knowledge"
    assert route["semantic_task"] == "mechanics"
    assert route["scan_ae"] is False
    assert route["local_knowledge_hit"] is True
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "净水厂总控" in answer
    assert "120 秒" in answer
    assert "澄清净化单元" in answer
    assert "绝对重子完美净化单元" in answer
    assert "不能普通超频" in answer
    assert "恢复 AE" not in answer


def test_water_line_why_slow_troubleshooting_and_level_alias() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    why_slow = advisor.diagnose(text="净化水线为什么这么慢")
    why_answer = why_slow["diagnosis"]["answer"]
    assert why_slow["mode"] == "knowledge"
    assert why_slow["route"]["scan_ae"] is False
    assert any(
        item.startswith("并行|")
        for item in why_slow["route"]["required_review_terms"]
    )
    assert "120 秒" in why_answer
    assert "不能普通超频" in why_answer
    assert "调试模式" in why_answer
    assert "数据棒" in why_answer

    trouble = advisor.diagnose(text="净水线卡住不运行怎么办")
    trouble_answer = trouble["diagnosis"]["answer"]
    assert trouble["route"]["scan_ae"] is False
    assert any(
        item.startswith("30 秒|")
        for item in trouble["route"]["required_review_terms"]
    )
    assert "总控" in trouble_answer
    assert "覆盖板" in trouble_answer
    assert "输入流体和输出空间" in trouble_answer

    level = advisor.diagnose(text="一级水线怎么加速")
    level_answer = level["diagnosis"]["answer"]
    assert level["route"]["scan_ae"] is False
    assert any(
        item.startswith("级水线|")
        for item in level["route"]["required_review_terms"]
    )
    assert "澄清净化单元" in level_answer
    assert "LuV" in level_answer
    assert "加速生物调谐器" not in level_answer
    assert "不能普通超频" in level_answer
    candidates = advisor._online_wiki_candidates("一级水线怎么加速")
    assert all(
        "加速生物调谐器" not in item["url"]
        for item in candidates
    )


def test_short_gtnh_topics_default_to_knowledge_unless_live_state_is_asked() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )

    knowledge = advisor._semantic_route("星门是什么")
    assert knowledge["route"] == "knowledge"
    assert knowledge["semantic_task"] == "mechanics"
    assert knowledge["scan_ae"] is False

    live_state = advisor._semantic_route("高炉停机了吗")
    assert live_state["scan_ae"] is True


def test_machine_startup_fault_uses_controller_troubleshooting_without_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    text = "我的 EBF 已经接电了，为什么还是不开始加工？"
    route = advisor._semantic_route(text)
    result = advisor.diagnose(text=text)
    answer = result["diagnosis"]["answer"]

    assert route["route"] == "knowledge"
    assert route["semantic_task"] == "mechanics"
    assert route["knowledge_intent"] == "troubleshooting"
    assert route["scan_ae"] is False
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "结构是否完整" in answer
    assert "EU/t" in answer
    assert "线圈温度" in answer
    assert "维护仓" in answer
    assert "消声仓" in answer
    assert "恢复 AE" not in answer


def test_dual_hatch_tier_skip_question_explains_power_boundary_without_ae() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    text = "为什么机器双仓升压后明明电流够却还会跳电"
    route = advisor._semantic_route(text)
    result = advisor.diagnose(text=text)
    answer = result["diagnosis"]["answer"]

    assert route["route"] == "knowledge"
    assert route["semantic_task"] == "mechanics"
    assert route["scan_ae"] is False
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert "4A IV" in answer
    assert "1A LuV" in answer
    assert "普通能源仓每个最多约 2A" in answer
    assert "16 倍" in answer
    assert "第三个 IV 能源仓" in answer


def test_ebf_tier_skips_ev_recipe_with_two_hv_energy_hatches() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    text = "EBF配方要EV，但是只有HV能源仓怎么办"
    route = advisor._semantic_route(text)
    result = advisor.diagnose(text=text)
    answer = result["diagnosis"]["answer"]

    assert route["route"] == "knowledge"
    assert route["semantic_task"] == "mechanics"
    assert route["knowledge_intent"] == "tier_skip"
    assert route["scan_ae"] is False
    assert "两个 HV 普通能源仓" in answer
    assert "4A HV=1A EV" in answer
    assert "单个 HV 仓不够" in answer
    assert "线圈温度" in answer


def test_knowledge_intent_selects_structure_answer() -> None:
    class _StructureAdvisor(BaseSituationAdvisor):
        def _semantic_knowledge_intent(self, text: str) -> str:
            return "structure"

    advisor = _StructureAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor.diagnose(text="放热壁炉要多少方块？")
    answer = result["diagnosis"]["answer"]
    assert "尺寸：23×23×43" in answer
    assert "壁炉机械方块：1800-1918" in answer
    assert "加热线圈" in answer
    assert "不能把所有上限直接相加" in answer
    assert "并行" not in result["diagnosis"]["answer"].split("。")[0]


def test_ichorium_recipe_uses_local_fact() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor.diagnose(text="灵宝怎么做？")
    assert "灵液" in result["diagnosis"]["answer"]
    assert result["observation"]["services"]["ae_inventory"]["called"] is False


def test_non_gtnh_chat_uses_casual_route() -> None:
    greeting = route_question("你好，最近怎么样？")
    weather = route_question("今天天气不错，聊聊天吧")
    assert greeting["route"] == "casual_chat"
    assert greeting["question_type"] == "casual"
    assert greeting["scan_ae"] is False
    assert weather["route"] == "casual_chat"


def test_semantic_router_prefers_local_gtnh_fact() -> None:
    class _StubRouter:
        def classify(self, text: str):
            return {
                "route": ("casual", 0.51),
                "intent": ("structure", 0.94),
            }

    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=True,
    )
    advisor.model = object()
    advisor.semantic_router = _StubRouter()

    route = advisor._semantic_route("放热壁炉要多少方块？")
    assert route["route"] == "knowledge"
    assert route["scan_ae"] is False
    assert route["local_knowledge_hit"] is True
    assert advisor._semantic_knowledge_intent("放热壁炉要多少方块？") == "structure"


def test_process_preamble_is_removed() -> None:
    assert (
        BaseSituationAdvisor._clean_answer("我查一下相关资料。基础并行是 256。")
        == "基础并行是 256。"
    )
    assert BaseSituationAdvisor._clean_answer("稍等，马上告诉你。") == "马上告诉你。"
    assert (
        BaseSituationAdvisor._valid_lora_answer(
            "星门怎么开",
            "星门怎么开？",
        )
        is False
    )


def test_private_casual_chat_does_not_reuse_gtnh_history() -> None:
    from contextlib import nullcontext

    import torch

    class _Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __init__(self) -> None:
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            self.messages = list(messages)
            return "prompt"

        def __call__(self, text, return_tensors=None):
            return {"input_ids": torch.tensor([[1]])}

        def decode(self, tokens, skip_special_tokens=True):
            return "你好呀"

    class _Model:
        def disable_adapter(self):
            return nullcontext()

        def generate(self, **kwargs):
            return torch.tensor([[1, 2]])

    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    advisor.model = _Model()
    advisor.tokenizer = _Tokenizer()
    result = advisor.chat(
        "你好",
        conversation_history=[
            {"role": "user", "content": "灵宝怎么做"},
            {"role": "assistant", "content": "灵宝需要灵液、虚空金属和锇铱合金。"},
        ],
    )

    assert result["diagnosis"]["answer"] == "你好呀"
    system_prompt = advisor.tokenizer.messages[0]["content"]
    assert "inventory_query" in system_prompt
    assert "base_advice" in system_prompt
    assert "knowledge_fact" in system_prompt
    assert "casual_chat" in system_prompt
    assert "当前对话类型：casual_chat" in system_prompt
    assert "普通聊天时像熟悉的群友" in system_prompt
    assert advisor.tokenizer.messages[1] == {"role": "user", "content": "你好"}


def test_local_wiki_snapshot_contains_machine_pages_without_network() -> None:
    store = WikiSnapshotStore(ROOT / "knowledge" / "wiki_snapshot.jsonl")
    hits = store.search("Large Boiler")
    assert hits
    assert hits[0].title == "Large Boiler"
    assert "MV tier multiblock" in hits[0].text


def test_wiki_snapshot_resolves_english_name_alias() -> None:
    store = WikiSnapshotStore(ROOT / "knowledge" / "wiki_zh_snapshot.jsonl")
    hits = store.search("Eye of Harmony", limit=1)

    assert hits
    assert hits[0].title == "鸿蒙之眼"
    chinese_material = store.search("对立合金")
    assert chinese_material
    assert chinese_material[0].title == "对立合金"

    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor._answer_from_knowledge(
        "Large Boiler",
        {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
        },
    )
    assert "MV tier multiblock" in result["diagnosis"]["answer"]
    assert result["observation"]["services"]["ae_inventory"]["called"] is False

    bilingual = WikiSnapshotStore(
        [
            ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
            ROOT / "knowledge" / "wiki_snapshot.jsonl",
        ]
    )
    chinese_hits = bilingual.search("对立合金怎么做")
    assert chinese_hits
    assert chinese_hits[0].title == "对立合金"
    assert "搅拌 → 烧制 → 冷却" in chinese_hits[0].text


def test_exact_wiki_entity_precedes_broad_static_section() -> None:
    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT / ".does-not-load",
        adapter_dir=ROOT / ".does-not-load",
        chat_model_path=ROOT / ".does-not-load",
        image_model_path=ROOT / ".does-not-load",
        device="cpu",
        semantic_routing=False,
    )
    result = advisor._answer_from_knowledge(
        "部件装配线",
        {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
        },
    )
    answer = result["diagnosis"]["answer"]
    assert "部件装配线" in answer
    assert "固定制作 64" in answer
    assert "装配线切片" not in answer
    assert "Tengam" not in answer

    structure = advisor._search_wiki_snapshot("部件装配线要什么方块")
    assert structure
    assert "尺寸：33×9×10" in structure["facts"][0]
    assert "强化镀铱机械方块,516-646" in structure["facts"][0]
    assert "造价与备料" not in structure["facts"][0]

    mega_structure = advisor._search_wiki_snapshot("巨型合金冶炼炉要多少方块")
    assert mega_structure
    assert "尺寸：11×11×20" in mega_structure["facts"][0]
    assert "加热线圈" in mega_structure["facts"][0]
    assert "360" in mega_structure["facts"][0]

    centrifuge = advisor._answer_from_knowledge(
        "离心中枢要什么方块",
        {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
        },
    )
    centrifuge_answer = centrifuge["diagnosis"]["answer"]
    assert "尺寸：17×17×17" in centrifuge_answer
    assert "防震机械方块" in centrifuge_answer
    assert "燃煤锅炉" not in centrifuge_answer

    dtpf = advisor._search_wiki_snapshot("DTPF")
    assert dtpf
    assert dtpf["heading"] == "超维度等离子锻炉"
    coal = advisor._search_wiki_snapshot("CoAL")
    assert coal
    assert coal["heading"] == "部件装配线"

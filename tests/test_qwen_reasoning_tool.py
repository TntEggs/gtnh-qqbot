from __future__ import annotations

from pathlib import Path

from src.base_advisor.runtime import BaseSituationAdvisor
from src.base_advisor.reasoning_tool import QwenReasoningTool

ROOT = Path(__file__).resolve().parents[1]


def test_process_reasoning_plan_contains_bounded_checks() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "怎么给冰箱加速",
        task_type="process",
        route={
            "scan_ae": False,
            "route_evidence": ["process_optimization_cue"],
            "decision_trace": {
                "steps": [
                    {"step": "entity_resolution"},
                    {"step": "realtime_gate"},
                ]
            },
        },
        quick_fact={"id": "generic_freezer_process_speed", "names": ["冰箱"]},
    )

    assert plan.entity == "冰箱"
    assert plan.live_data_required is False
    assert "quick_fact:generic_freezer_process_speed" in plan.evidence
    step_names = {item["step"] for item in plan.steps}
    assert {
        "resolve_entity",
        "select_calculator",
        "check_power_maintenance",
        "explain_speed_cost",
        "check_parallel_upgrade",
    } <= step_names
    prompt = plan.prompt()
    assert "Qwen 内部推理工具计划" in prompt
    assert "不要原样输出步骤" in prompt
    assert "不要输出隐藏思考过程" in prompt
    assert "置信度必须达到 0.80" in prompt
    assert "AI 提醒与参考资料由运行时追加" in prompt


def test_question_frame_reads_all_clauses_before_answering() -> None:
    tool = QwenReasoningTool()
    question = (
        "EBF炉温已经够了，先升供电还是换线圈？"
        "顺便不要看AE，只根据机制回答，另外说明为什么耗电会增加。"
    )
    frame = tool.read_question(
        question,
        route={"entities": ["EBF"]},
    )

    assert frame["schema"] == "qwen_question_frame.v1"
    assert frame["is_multi_clause"] is True
    assert frame["all_clauses_must_be_read"] is True
    assert len(frame["clauses"]) >= 3
    assert any("炉温已经够了" in item for item in frame["premises"])
    assert any("不要看AE" in item for item in frame["constraints"])
    assert {"cause", "comparison"} <= set(frame["requested_aspects"])
    assert frame["entities"] == ["EBF"]


def test_reviewer_rejects_answer_that_ignores_a_later_query_clause() -> None:
    tool = QwenReasoningTool()
    question = (
        "EBF烧太慢怎么提速？"
        "另外AE里还剩多少升级材料？"
    )
    plan = tool.prepare(
        question,
        task_type="mixed",
        route={"scan_ae": True, "entities": ["EBF"]},
    )
    answer = "先检查供电和维护，再提高电压超频，仍不够就增加物理并行。"

    review = tool.review(answer, plan)

    assert review["passed"] is False
    assert "unaddressed_query_clause" in review["issues"]
    assert review["unaddressed_clauses"]


def test_user_instruction_contract_is_extracted_and_enforced() -> None:
    tool = QwenReasoningTool()
    question = (
        "先说结论，三句话以内，用列表分点；"
        "不要提Minecraft，也不要反问。"
    )
    frame = tool.read_question(
        question,
        route={"entities": ["EBF"]},
    )
    ids = {item["id"] for item in frame["user_instructions"]}

    assert {
        "conclusion_first",
        "sentence_limit",
        "bullet_list",
        "excluded_term",
        "no_followup_question",
    } <= ids

    plan = tool.prepare(
        "EBF怎么提速，先说结论，三句话以内，不要提Minecraft",
        task_type="process",
        route={"scan_ae": False, "entities": ["EBF"]},
    )
    bad = (
        "EBF 是一个多方块机器。"
        "Minecraft 原版高炉也可以加燃料。"
        "线圈也值得继续升级。"
        "你还需要补充什么信息？"
    )
    review = tool.review(bad, plan)

    assert review["passed"] is False
    assert review["instruction_compliance"] < 1.0
    assert "instruction_violation:conclusion_first" in review["issues"]
    assert "instruction_violation:sentence_limit" in review["issues"]
    assert "instruction_violation:excluded_term" in review["issues"]


def test_verified_fallback_obeys_bullet_format_instruction() -> None:
    tool = QwenReasoningTool()
    question = "EBF太慢怎么办，用列表分点，先说结论"
    plan = tool.prepare(
        question,
        task_type="process",
        route={"scan_ae": False, "entities": ["EBF"]},
    )
    answer = tool.compose_verified_fallback(
        question,
        "先确认供电和维护，再提高电压超频。达到炉温后增加物理并行。",
        plan,
    )

    assert answer.startswith("- 结论：")
    assert "\n- 依据：" in answer
    assert "\n- 下一步：" in answer


def test_verified_fallback_obeys_excluded_term_instruction() -> None:
    tool = QwenReasoningTool()
    question = "EBF炉温够了为什么还慢，不要提Minecraft，先说结论"
    plan = tool.prepare(
        question,
        task_type="process",
        route={"scan_ae": False, "entities": ["EBF"]},
    )
    answer = tool.compose_verified_fallback(
        question,
        (
            "若是 Minecraft 原版高炉，只能增加设备。"
            "若是 GTNH 工业高炉 EBF，先确认供电和维护；"
            "再提高电压超频，达到炉温后增加物理并行。"
        ),
        plan,
    )

    assert "Minecraft" not in answer
    assert "供电" in answer
    assert "并行" in answer


def test_reasoning_tool_rejects_intro_only_or_english_answers() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "怎么给冰箱加速",
        task_type="process",
        route={"scan_ae": False},
    )

    english_intro = tool.review(
        "The Endothermic Fridge is a ZPM tier multiblock for cooling ingots.",
        plan,
    )
    assert english_intro["passed"] is False
    assert "not_simplified_chinese" in english_intro["issues"]
    assert "process_answer_has_no_action" in english_intro["issues"]

    chinese_intro = tool.review(
        "吸热冰箱是一个 ZPM 阶段的多方块机器。",
        plan,
    )
    assert chinese_intro["passed"] is False
    assert "process_answer_has_no_action" in chinese_intro["issues"]

    actionable = tool.review(
        "先确认供电和维护，再开启 Cryotheum 提高爬升速度，并用 256 并行扩吞吐。",
        plan,
    )
    assert actionable["passed"] is True
    assert actionable["issues"] == []


def test_reasoning_tool_rejects_verbatim_evidence_copy() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "EBF 烧得太慢怎么办",
        task_type="process",
        route={"scan_ae": False},
        quick_fact={"id": "ebf_process_speed", "names": ["EBF"]},
    )
    evidence = (
        "先确认能源仓供电稳定、维护仓无故障；再提高可承受电压进行"
        "有损超频。线圈主要解决配方炉温门槛，达到炉温后再考虑多台并行。"
    )

    review = tool.review(evidence, plan, evidence=evidence)

    assert review["passed"] is False
    assert "verbatim_evidence_copy" in review["issues"]


def test_reasoning_tool_detects_question_echo_around_copied_evidence() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "EBF 烧得太慢怎么办",
        task_type="process",
        route={"scan_ae": False},
        quick_fact={"id": "ebf_process_speed", "names": ["EBF"]},
    )
    evidence = (
        "先确认能源仓供电稳定、维护仓无故障；再提高可承受电压进行"
        "有损超频。线圈主要解决配方炉温门槛，达到炉温后再考虑多台并行。"
    )
    copied_with_heading = "EBF 烧得太慢怎么办？" + evidence

    review = tool.review(
        copied_with_heading,
        plan,
        evidence=evidence,
    )

    assert review["passed"] is False
    assert "question_echo" in review["issues"]
    assert "verbatim_evidence_copy" in review["issues"]


def test_reasoning_tool_rejects_claims_not_supported_by_evidence() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "大冰箱和吸热冰箱哪个更适合扩产能",
        task_type="process",
        route={"scan_ae": False},
        quick_fact={"id": "generic_freezer_process_speed", "names": ["大冰箱"]},
    )
    evidence = (
        "大冰箱是真空冷冻机，靠供电、普通有损超频和多台物理并行提速；"
        "吸热冰箱需要持续运行，并用超频和 256 并行扩吞吐。"
    )
    hallucinated = (
        "大冰箱负责蒸汽和高温能量输出，吸热冰箱负责加热和分解化学反应产物，"
        "所以需要蒸汽时选大冰箱，否则选吸热冰箱。"
    )

    review = tool.review(hallucinated, plan, evidence=evidence)

    assert review["passed"] is False
    assert "unsupported_claims" in review["issues"]


def test_reasoning_tool_rejects_entity_only_answer_to_explanatory_question() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "为什么机器双IV能源仓明明电流够却跳电",
        task_type="mechanics",
        route={"scan_ae": False},
    )
    review = tool.review("双仓升压", plan)

    assert review["passed"] is False
    assert "answer_is_entity_only" in review["issues"]
    assert "explanatory_question_has_no_explanation" in review["issues"]


def test_reasoning_tool_rejects_unrequested_minecraft_branch_for_ebf() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "EBF炉温已经够了，为什么产能上不去",
        task_type="process",
        route={"scan_ae": False},
    )
    answer = (
        "结论：先查供电。依据：炉温已满足。下一步："
        "若是 Minecraft 原版高炉，就加燃料；若是 EBF，就提高供电和并行。"
    )

    review = tool.review(answer, plan)

    assert review["passed"] is False
    assert "irrelevant_rival_machine_branch" in review["issues"]


def test_supported_numbers_with_different_spacing_are_not_false_positives() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "吸热冰箱怎么扩产能",
        task_type="process",
        route={"scan_ae": False},
    )
    evidence = (
        "吸热冰箱可以吃满 256 并行；开启冷却液后爬升速度约提高 5 倍。"
        "先确认持续供电，再用可承受电压超频，因此并行和供电缺一不可。"
    )
    answer = (
        "结论：先保证持续运行和超频供电，再吃满256并行扩吞吐。\n"
        "依据：证据说明并行上限是256，开启冷却液后爬升速度约提高5倍。\n"
        "下一步：先查供电和冷却液供给，再确认256并行能稳定运行。"
    )

    review = tool.review(answer, plan, evidence=evidence)

    assert "unsupported_claims" not in review["issues"]


def test_reasoning_tool_rejects_thin_process_answer_that_drops_quantities() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "部装烧太慢怎么办",
        task_type="process",
        route={"scan_ae": False},
    )
    evidence = (
        "部件装配线先检查部件外壳等级，外壳决定最高配方并给低阶配方提速。"
        "它固定一次做 64 个部件，配方成本和时间比普通装配线低约 25%；"
        "再用多安培或激光能源仓做可承受超频。"
    )
    thin = "部装先升外壳，再做超频和并行。"

    review = tool.review(thin, plan, evidence=evidence)

    assert review["passed"] is False
    assert "process_omits_evidence_quantities" in review["issues"]
    assert "insufficient_evidence_coverage" in review["issues"]


def test_reviewer_requires_route_specific_must_include_facts() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "净水线卡住不运行怎么办",
        task_type="process",
        route={"scan_ae": False},
    )
    review = tool.review(
        "先检查总控供电和输入。",
        plan,
        required_terms=("数据棒", "覆盖板", "30 秒", "等级"),
    )

    assert review["passed"] is False
    assert "missing_required_fact" in review["issues"]
    assert review["missing_required_terms"] == [
        "数据棒",
        "覆盖板",
        "30 秒",
        "等级",
    ]

    alternative = tool.required_terms_missing(
        "先看总控和闪存，检查机器控制覆盖板，等待 30s，确认阶段。",
        ("数据棒|闪存", "覆盖板|机器控制覆盖板", "30 秒|30s", "等级|阶段"),
    )
    assert alternative == []


def test_verified_fallback_switches_to_next_bottleneck_after_premise() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "EBF 炉温已经够了，为什么产能上不去",
        task_type="process",
        route={"scan_ae": False},
    )
    evidence = (
        "线圈决定能否达到配方炉温门槛。"
        "供电稳定后再用更高电压超频缩短时间。"
        "达到炉温后还可以增加 EBF 物理并行。"
    )

    answer = tool.compose_verified_fallback("EBF 炉温已经够了，为什么产能上不去", evidence, plan)

    assert "炉温前提已经满足" in answer
    assert "供电" in answer
    assert "超频" in answer
    assert "无法达到配方炉温" not in answer


def test_verified_fallback_keeps_both_comparison_entities() -> None:
    tool = QwenReasoningTool()
    question = "大冰箱和吸热冰箱哪个更适合扩产能"
    plan = tool.prepare(
        question,
        task_type="process",
        route={"scan_ae": False},
    )
    evidence = (
        "大冰箱就是真空冷冻机，主要靠超频和多台物理并行。"
        "吸热冰箱会持续提速，并支持 256 并行。"
        "两者都依赖稳定供电。"
    )

    answer = tool.compose_verified_fallback(question, evidence, plan)

    assert "大冰箱" in answer
    assert "吸热冰箱" in answer
    assert "供电" in answer
    assert "目标吞吐" in answer


def test_reasoning_tool_rejects_one_sided_comparison_and_premise_contradiction() -> None:
    tool = QwenReasoningTool()
    comparison_plan = tool.prepare(
        "大冰箱和吸热冰箱哪个更适合扩产能",
        task_type="process",
        route={"scan_ae": False},
        quick_fact={"id": "generic_freezer_process_speed", "names": ["冰箱"]},
    )
    comparison = tool.review("大冰箱更适合扩产能。", comparison_plan)

    assert comparison_plan.comparison_entities == ("大冰箱", "吸热冰箱")
    assert any(
        "比较题必须同时回答双方" in item
        for item in comparison_plan.constraints
    )
    assert comparison["passed"] is False
    assert "comparison_missing_entity" in comparison["issues"]
    assert "comparison_missing_condition" in comparison["issues"]

    alias_answer = tool.review(
        "如果目标是高并行吞吐，真空冷冻机可以靠多台物理并行扩展；"
        "吸热冰箱则适合已经持续运行并吃满 256 并行的阶段。"
        "因此选择取决于供电、持续运行条件和目标吞吐，而不是只比较单次速度。",
        comparison_plan,
    )
    assert "comparison_missing_entity" not in alias_answer["issues"]

    premise_plan = tool.prepare(
        "EBF 线圈温度已经够了，为什么产能上不去",
        task_type="process",
        route={"scan_ae": False},
    )
    contradiction = tool.review(
        "EBF 线圈温度已经够了，但无法达到配方热量门槛，"
        "所以需要继续升级线圈。",
        premise_plan,
    )
    assert contradiction["passed"] is False
    assert "contradicts_question_premise" in contradiction["issues"]

    meta = tool.review(
        "结论、依据、条件、下一步：条件是同时涉及两个对象，不能单独提高一个。"
        "依据是先看线圈门槛，下一步是继续检查。",
        premise_plan,
    )
    assert meta["passed"] is False
    assert "meta_instruction_instead_of_answer" in meta["issues"]


def test_evidence_synthesis_lets_qwen_explain_instead_of_copying() -> None:
    advisor = _SynthesisAdvisor()
    route = {
        "scan_ae": False,
        "question_type": "objective",
        "route": "knowledge",
        "semantic_task": "process",
        "task_type": "process",
        "intent_prompt": "用简体中文直接回答。",
    }
    evidence = (
        "先确认能源仓供电稳定、维护仓无故障；再提高可承受电压进行"
        "有损超频。线圈主要解决配方炉温门槛，达到炉温后再考虑多台并行。"
    )
    expected = advisor.responses[0]
    answer, meta = advisor._synthesize_from_evidence(
        "EBF 烧得太慢怎么办",
        route,
        evidence,
        ["knowledge/gtnh_quick_facts.json"],
    )

    assert meta["accepted"] is True
    assert answer == expected
    assert "因为" in answer
    assert answer != evidence


def test_evidence_synthesis_falls_back_when_qwen_only_copies() -> None:
    advisor = _SynthesisAdvisor()
    advisor.responses = [
        (
            "先确认能源仓供电稳定、维护仓无故障；再提高可承受电压进行"
            "有损超频。线圈主要解决配方炉温门槛，达到炉温后再考虑多台并行。"
        )
    ] * 3
    route = {
        "scan_ae": False,
        "question_type": "objective",
        "route": "knowledge",
        "semantic_task": "process",
        "task_type": "process",
    }
    evidence = advisor.responses[0]

    answer, meta = advisor._synthesize_from_evidence(
        "EBF 烧得太慢怎么办",
        route,
        evidence,
        ["knowledge/gtnh_quick_facts.json"],
    )

    assert answer != evidence
    assert answer.startswith("结论：")
    assert "\n依据：" in answer
    assert "\n下一步：" in answer
    assert meta["accepted"] is False
    assert meta["fallback"] == "verified_evidence_composer"
    assert meta["attempts"][-1]["issues"]


def test_required_fact_fallback_preserves_complete_evidence_card() -> None:
    advisor = _SynthesisAdvisor()
    advisor.responses = ["不知道"] * 3
    route = {
        "scan_ae": False,
        "question_type": "objective",
        "route": "knowledge",
        "semantic_task": "process",
        "task_type": "process",
        "required_review_terms": ["120 秒", "数据棒", "输入", "输出"],
    }
    evidence = (
        "净水线总控按 120 秒周期运行。"
        "数据棒用于连接总控和净化单元；检查输入与输出空间。"
        "各净化单元不能普通超频。"
    )

    answer, meta = advisor._synthesize_from_evidence(
        "净化水线为什么这么慢",
        route,
        evidence,
        ["knowledge/gtnh_quick_facts.json"],
    )

    assert answer == evidence
    assert meta["fallback"] == "complete_required_evidence"
    assert "数据棒" in answer
    assert "输入" in answer
    assert "输出" in answer


def test_larger_reasoning_qwen_is_tried_before_small_model_fallback() -> None:
    advisor = _ReasoningAdvisor()
    route = {
        "scan_ae": False,
        "question_type": "objective",
        "route": "knowledge",
        "semantic_task": "process",
        "task_type": "process",
    }
    evidence = (
        "EBF 先确认供电和维护，再提高可承受电压做有损超频；"
        "线圈满足炉温门槛，达到门槛后再考虑物理并行。"
    )

    answer, meta = advisor._synthesize_from_evidence(
        "EBF 炉温已经够了，为什么产能上不去",
        route,
        evidence,
        ["knowledge/gtnh_quick_facts.json"],
    )

    assert meta["backend"] == "reasoning_model"
    assert meta["accepted"] is True
    assert "结论：" in answer
    assert "依据：" in answer
    assert "下一步：" in answer


class _SynthesisAdvisor(BaseSituationAdvisor):
    def __init__(self) -> None:
        import tempfile

        self._temp = tempfile.TemporaryDirectory()
        root = Path(self._temp.name)
        base = root / "base"
        adapter = root / "adapter"
        base.mkdir()
        adapter.mkdir()
        super().__init__(
            base_model_dir=base,
            adapter_dir=adapter,
            chat_model_path=root / "missing-chat",
            image_model_path=root / "missing-image",
            device="cpu",
            semantic_routing=False,
            static_knowledge_paths=(),
            wiki_snapshot_path=root / "missing-wiki",
        )
        self.responses = [
            "先查供电和维护；如果它们稳定，再提高电压超频。"
            "因为线圈主要解决配方炉温门槛，所以它不是无条件提速。"
        ]

    def _lora_knowledge_answer(
        self,
        query: str,
        max_new_tokens: int = 192,
        purpose_prompt: str | None = None,
        sample: bool = False,
        evidence: str | None = None,
        use_adapter: bool = True,
    ) -> str:
        assert purpose_prompt is not None
        assert "本轮已核对证据" in purpose_prompt
        assert "不要逐字复述证据" in purpose_prompt
        assert evidence
        return self.responses.pop(0)


class _ReasoningAdvisor(BaseSituationAdvisor):
    def __init__(self) -> None:
        import tempfile

        self._temp = tempfile.TemporaryDirectory()
        root = Path(self._temp.name)
        base = root / "base"
        adapter = root / "adapter"
        reasoning = root / "reasoning"
        for path in (base, adapter, reasoning):
            path.mkdir()
        super().__init__(
            base_model_dir=base,
            adapter_dir=adapter,
            chat_model_path=root / "missing-chat",
            image_model_path=root / "missing-image",
            device="cpu",
            semantic_routing=False,
            static_knowledge_paths=(),
            wiki_snapshot_path=root / "missing-wiki",
            reasoning_model_dir=reasoning,
        )

    def _reasoning_model_answer(
        self,
        question: str,
        evidence: str,
        *,
        correction: str = "",
        required_terms: tuple[str, ...] | list[str] = (),
    ) -> str:
        assert "炉温" in evidence
        return (
            "结论：炉温已满足时，瓶颈应优先查供电和可承受超频。\n"
            "依据：证据把供电、维护、超频和线圈炉温门槛分开限制；"
            "因此不能继续把线圈当作唯一提速手段。\n"
            "下一步：先稳定供电和维护，再提高可承受电压超频；"
            "仍不够时增加物理并行。"
        )


def test_reasoning_tool_marks_missing_live_data_without_inventing_state() -> None:
    tool = QwenReasoningTool()
    plan = tool.prepare(
        "基地下一步做什么",
        task_type="planning",
        route={"scan_ae": True, "route_evidence": ["live_context"]},
        live_data_available=False,
    )

    assert plan.live_data_required is True
    assert any("实时数据不可用" in item for item in plan.constraints)
    step_names = {item["step"] for item in plan.steps}
    assert "list_observed_state" in step_names
    assert "rank_bottleneck" in step_names


def test_knowledge_fallback_rethinks_until_confidence_threshold() -> None:
    class _WikiStub:
        def search(self, query: str):
            return None, None

        def learn(self, evidence) -> bool:
            return False

    class _AdvisorStub(BaseSituationAdvisor):
        def __init__(self) -> None:
            super().__init__(
                base_model_dir=ROOT / ".does-not-load",
                adapter_dir=ROOT / ".does-not-load",
                chat_model_path=ROOT / ".does-not-load",
                image_model_path=ROOT / ".does-not-load",
                device="cpu",
                semantic_routing=False,
                static_knowledge_paths=(),
                wiki_snapshot_path=ROOT / ".does-not-load",
                wiki_client=_WikiStub(),
            )
            self.prompts: list[str] = []
            self.responses = [
                "The mystery freezer is a multiblock machine.",
                "这台机器是一个多方块设备。",
                    "先确认供电和维护，再开启冷却液提高速度，并用并行扩吞吐；"
                    "因为这些条件决定瓶颈，所以不能只换机器。",
            ]

        def _lora_knowledge_answer(
            self,
            query: str,
            max_new_tokens: int = 192,
            purpose_prompt: str | None = None,
            sample: bool = False,
            evidence: str | None = None,
            use_adapter: bool = True,
        ) -> str:
            self.prompts.append(str(purpose_prompt or ""))
            return self.responses.pop(0)

    advisor = _AdvisorStub()
    result = advisor._answer_from_knowledge(
        "未知机器怎么提速",
        {
            "task_type": "process",
            "semantic_task": "process",
            "question_type": "objective",
            "route": "knowledge",
            "scan_ae": False,
            "intent_prompt": "用简体中文直接回答。",
            "decision_trace": {"steps": [{"step": "intent_resolution"}]},
        },
    )

    assert len(advisor.prompts) == 3
    assert "Qwen 内部推理工具计划" in advisor.prompts[0]
    assert "内部工具重试要求" in advisor.prompts[1]
    assert "内部工具重试要求" in advisor.prompts[2]
    assert "not_simplified_chinese" in advisor.prompts[1]
    assert result["diagnosis"]["answer"].startswith("先确认供电")
    assert result["route"]["qwen_reasoning_plan"]["schema"] == "qwen_reasoning_plan.v1"
    assert result["route"]["qwen_reasoning_review"]["passed"] is True
    assert result["route"]["qwen_reasoning_review"]["confidence"] >= 0.8
    attempts = result["route"]["qwen_reasoning_attempts"]
    assert [item["passed"] for item in attempts] == [False, False, True]

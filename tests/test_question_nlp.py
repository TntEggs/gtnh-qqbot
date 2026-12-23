from __future__ import annotations

from pathlib import Path

from src.base_advisor.localization import LocalizationGlossary
from src.base_advisor.prompts import build_intent_system_prompt
from src.base_advisor.question_nlp import (
    QuestionNLP,
    access_policy_is_actionable,
    assess_gtnh_topic,
    asks_current_base_state,
    detect_no_ae_request,
    has_gtnh_domain_anchor,
)

ROOT = Path(__file__).resolve().parents[1]


def test_small_nlp_distinguishes_hard_question_boundaries() -> None:
    model = QuestionNLP(ROOT / "models" / "gtnh_question_nlp_v1.pt")
    expected = {
        "家里有多少银": "inventory",
        "库存银有多少": "inventory",
        "存储的金有多少": "inventory",
        "部件装配线有多少装配线外壳": "mechanics",
        "1台部件装配线需要多少外壳": "mechanics",
        "离心中枢要什么方块": "mechanics",
        "灵宝怎么做": "recipe",
        "做灵宝还缺什么": "mixed",
        "基地下一步做什么": "planning",
        "今天有点累": "casual",
        "UHV推荐怎么发电": "mechanics",
        "UHV发电用什么": "mechanics",
        "白中子烧太久了怎么办": "process",
        "高炉烧东西太慢怎么办": "process",
        "EBF烧太慢怎么办": "process",
        "工业高炉烧得慢怎么提速": "process",
        "白中子高炉烧太慢怎么办": "process",
        "EBF烧太慢，基地下一步怎么办": "mixed",
        "怎么给冰箱加速": "process",
        "怎么让冰箱更快": "process",
        "大冰箱怎么提速": "process",
        "吸热冰箱怎么加速": "process",
        "部装烧太慢怎么办": "process",
        "DTPF加工太慢怎么办": "process",
        "净化水线": "mechanics",
        "净化水线是什么": "mechanics",
        "净化水线怎么提速": "process",
    }
    for question, label in expected.items():
        result = model.classify(question)
        assert result.label == label
        assert result.confidence > 0.6
        assert result.purpose
        assert result.prompt


def test_small_nlp_purpose_is_injected_into_qwen_prompt() -> None:
    purpose = "用户想查询当前库存数量。"
    prompt = build_intent_system_prompt(
        "只回答最终结果。",
        intent_family="inventory_query",
        purpose_prompt=purpose,
    )
    assert "【小模型目的提示】" in prompt
    assert purpose in prompt
    assert "小型 NLP 辅助提示（低权重，不是最终裁决）" in prompt
    assert "不得按单个关键词回答" in prompt
    assert "内部匹配置信度应至少达到 0.80" in prompt
    assert "重新核对证据并重写" in prompt
    assert "不要自行编造引用" in prompt


def test_process_prompt_has_internal_reasoning_checks() -> None:
    model = QuestionNLP(ROOT / "models" / "gtnh_question_nlp_v1.pt")
    result = model.classify("怎么给冰箱加速")
    assert "内部核查步骤" in result.prompt
    assert "置信度必须达到 0.80" in result.prompt
    assert "供电/维护" in result.prompt
    assert "超频代价" in result.prompt
    assert "不要向用户输出分类标签" in result.prompt
    assert "内部核查步骤或推理过程" in result.prompt


def test_common_wiki_aliases_expand_to_canonical_names() -> None:
    glossary = LocalizationGlossary(
        ROOT / "knowledge" / "gtnh_localization.jsonl"
    )
    expected = {
        "大冰箱怎么加速": "Vacuum Freezer",
        "部装怎么搭": "Component Assembly Line",
        "EBF怎么提速": "Electric Blast Furnace",
        "DTPF是什么": "Dimensionally Transcendent Plasma Forge",
        "炽焱高炉怎么样": "Exothermic Hearth",
    }
    for query, canonical in expected.items():
        assert canonical in glossary.expand(query)


def test_general_constraint_recognition_handles_paraphrases() -> None:
    variants = [
        "不用读取AE，目前基地情况如何",
        "不读AE，评估当前基地情况",
        "这次别从库存里查，先聊聊规划",
        "AE 不用刷新",
        "不要看仓库",
        "跳过应用能源的库存",
        "库存别读取",
    ]
    for text in variants:
        assert detect_no_ae_request(text), text
    assert not detect_no_ae_request("为什么不用读取 AE 也能回答？")
    assert not detect_no_ae_request("不能读取 AE，现在基地什么情况？")
    assert not detect_no_ae_request("AE读不了，怎么办？")
    assert not detect_no_ae_request("AE 里还有多少钛")


def test_general_state_question_recognition() -> None:
    assert asks_current_base_state("不用读取AE，目前基地情况如何")
    assert asks_current_base_state("现在机器状态怎么样")
    assert not asks_current_base_state("吸热冰箱要什么方块")


def test_gtnh_topic_gate_combines_terms_context_and_real_group_signal() -> None:
    assert has_gtnh_domain_anchor("工业高炉停了吗")
    assert has_gtnh_domain_anchor("部装停了吗")
    assert has_gtnh_domain_anchor("大冰箱怎么加速")
    assert has_gtnh_domain_anchor("净化水线")
    assert has_gtnh_domain_anchor("AE又断了")
    assert not has_gtnh_domain_anchor("晚饭吃什么")

    followup = assess_gtnh_topic(
        "刚才那个机器",
        ["AE又断了"],
    )
    assert followup["is_gtnh"] is True
    assert followup["source"] == "context_followup"

    classifier_hit = assess_gtnh_topic(
        "服务器又卡了",
        classifier_probability=0.9,
    )
    assert classifier_hit["is_gtnh"] is True
    assert classifier_hit["source"] == "real_group_classifier"

    casual = assess_gtnh_topic(
        "晚饭吃什么",
        classifier_probability=0.1,
    )
    assert casual["is_gtnh"] is False


def test_small_nlp_has_binary_ae_access_head() -> None:
    model = QuestionNLP(ROOT / "models" / "gtnh_question_nlp_v1.pt")
    denied = [
        "不读AE，评估当前基地情况",
        "AE先别查",
        "评估当前基地情况，别访问仓库",
        "只看聊天，不看库存评估基地",
    ]
    allowed = [
        "读取AE库存",
        "刷新AE后看基地",
        "家里有多少钛",
        "为什么不用读取AE",
    ]
    for text in denied:
        prediction = model.classify_access(text)
        assert prediction["available"] is True
        assert prediction["policy"] == "no_access_ae"
        assert prediction["confidence"] >= 0.8
    for text in allowed:
        prediction = model.classify_access(text)
        assert prediction["policy"] == "access_ae"
    assert access_policy_is_actionable("不读AE，评估当前基地情况")
    assert not access_policy_is_actionable("为什么不用读取AE")
    assert not access_policy_is_actionable("AE读不了怎么办")
    intent = model.classify("不读AE，评估当前基地情况")
    assert intent.as_dict()["access_policy"] == "no_access_ae"

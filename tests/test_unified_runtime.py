from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.base_advisor.unified_runtime import UnifiedGTNHAdvisor
from src.base_advisor.wiki_snapshot import WikiSnapshotStore


def _write_jsonl(path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.rendered = ""

    def apply_chat_template(self, messages, **kwargs):
        self.rendered = json.dumps(messages, ensure_ascii=False)
        return self.rendered

    def __call__(self, value, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    def decode(self, value, **kwargs):
        return self.answer


class _Model:
    def generate(self, *, input_ids, **kwargs):
        return torch.tensor([[1, 2, 3, 101, 102]])


def _snapshot(tmp_path):
    snapshot = tmp_path / "wiki.jsonl"
    _write_jsonl(
        snapshot,
        [
            {
                "pageid": 1,
                "title": "工业高炉",
                "url": "https://example.test/ebf",
                "updated": "2026-12-04T00:00:00Z",
                "text": (
                    "章节-简介=工业高炉（EBF）是 GTNH 的电力多方块机器。\n"
                    "炉温由线圈和输入电压共同决定。线圈先满足配方炉温门槛，"
                    "供电稳定后再进行有损超频；每升一级会增加功率代价。"
                    "炉温达到后可以用多台 EBF 物理并行提高吞吐。\n"
                    "属性-英文缩写=EBF\n"
                    "属性-英文维基=[https://example.test/ebf Electric Blast Furnace]"
                ),
            },
            {
                "pageid": 2,
                "title": "高炉",
                "url": "https://example.test/vanilla-furnace",
                "updated": "2026-12-04T00:00:00Z",
                "text": (
                    "高炉是 Minecraft 原版单方块机器，烧炼矿石的速度是普通熔炉的两倍，"
                    "燃料效率较低。它不是 GTNH 的工业高炉 EBF。"
                ),
            },
            {
                "pageid": 3,
                "title": "真空冷冻机",
                "url": "https://example.test/vacuum-freezer",
                "updated": "2026-12-04T00:00:00Z",
                "text": (
                    "真空冷冻机是用于冷却热锭和流体的多方块机器。"
                    "属性-俗称=大冰箱/冰箱"
                ),
            },
            {
                "pageid": 4,
                "title": "吸热冰箱",
                "url": "https://example.test/endothermic-fridge",
                "updated": "2026-12-04T00:00:00Z",
                "text": (
                    "吸热冰箱 EnF 是真空冷冻机的升级，拥有更高速度和并行。"
                    "属性-英文缩写=EnF"
                ),
            },
            {
                "pageid": 5,
                "title": "高压釜",
                "url": "https://example.test/autoclave",
                "updated": "2026-12-04T00:00:00Z",
                "text": (
                    "高压釜是用于高压化学反应的机器，需要水、流体和能源。"
                    "它不处理高炉烧炼配方。"
                ),
            },
        ],
    )
    return snapshot


def test_embedded_alias_resolves_natural_question(tmp_path) -> None:
    store = WikiSnapshotStore(_snapshot(tmp_path))

    hits = store.search("EBF烧太慢怎么办", limit=3)

    assert hits
    assert hits[0].title == "工业高炉"


@pytest.mark.parametrize(
    "question",
    [
        "EBF烧太慢怎么办",
        "高炉烧东西太慢怎么办",
    ],
)
def test_single_model_process_route_never_scans_ae(
    tmp_path,
    monkeypatch,
    question,
) -> None:
    answer = (
        "结论：EBF 提速先确认供电与维护，再提高可承受电压进行普通有损超频，"
        "每一级会提高功率代价。线圈主要解决配方炉温门槛，不能只当成提速件。"
        "炉温达到后再考虑多台 EBF 物理并行。\n\n"
        "依据：Wiki 说明供电、线圈和超频共同限制 EBF。\n\n"
        "下一步：先确认能源仓供电和维护，再逐级超频，最后评估并行。"
    )
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )
    tokenizer = _Tokenizer(answer)
    monkeypatch.setattr(
        advisor,
        "_load",
        lambda: (
            setattr(advisor, "model", _Model()),
            setattr(advisor, "tokenizer", tokenizer),
        ),
    )

    result = advisor.diagnose(
        text=question,
        conversation_history=[
            {"role": "user", "content": "我在做 EV 的铝粉处理"},
            {"role": "assistant", "content": "先检查能源仓供电。"},
        ],
    )

    assert result["route"]["task_type"] == "process"
    assert result["route"]["semantic_task"] == "process"
    assert result["route"]["scan_ae"] is False
    assert result["route"]["nlp_used"] is False
    assert result["route"]["single_model"] is True
    assert result["observation"]["services"]["ae_inventory"]["called"] is False
    assert result["route"]["wiki_hits"][0]["title"] == "工业高炉"
    assert "有损超频" in result["diagnosis"]["answer"]
    assert "物理并行" in result["diagnosis"]["answer"]
    assert "数据来源：" in result["diagnosis"]["answer"]
    assert "依据：" not in result["diagnosis"]["answer"]
    assert "下一步：" not in result["diagnosis"]["answer"]
    assert "AI 提醒" not in result["diagnosis"]["answer"]
    assert "玩家反馈" not in result["diagnosis"]["answer"]
    assert result["route"]["wiki_verification"]["topic_mismatch"] is False
    assert any(
        "工业高炉" in item.get("wiki_verification_topics", [])
        for item in result["route"]["single_model_generation"]["attempts"]
    )
    assert "EV 的铝粉处理" in tokenizer.rendered


def test_ambiguous_furnace_retrieves_both_mechanisms(tmp_path) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )

    _, _, metadata = advisor._wiki_evidence("高炉烧东西太慢怎么办")

    assert [item["title"] for item in metadata[:2]] == ["工业高炉", "高炉"]
    assert metadata[-1]["title"] == "快速事实"


@pytest.mark.parametrize(
    "question",
    ["EBF烧太慢怎么办", "高炉烧东西太慢怎么办"],
)
def test_ebf_quick_fact_gives_real_speedup_steps(tmp_path, question) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )

    evidence, source = advisor._quick_fact_evidence(question)

    assert source == (
        "knowledge/gtnh_quick_facts.json#ebf_process_speed"
    )
    assert "供电" in evidence
    assert "维护" in evidence
    assert "超频" in evidence
    assert "炉温" in evidence or "线圈" in evidence
    assert "并行" in evidence
    assert "功率代价" in evidence or "更高功率" in evidence


def test_common_community_alias_expands_to_wiki_title(tmp_path) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )

    queries = advisor._retrieval_queries("大冰箱怎么加速", "")

    assert "真空冷冻机" in queries


def test_purification_water_level_question_uses_exact_fact(tmp_path) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )

    evidence, source = advisor._quick_fact_evidence("净化水一共有几个等级")
    queries = advisor._retrieval_queries("净化水一共有几个等级", "")

    assert source == (
        "knowledge/gtnh_quick_facts.json#purification_water_line"
    )
    assert "8 个标准等级" in evidence
    assert "净化水" in queries


def test_purification_level_answer_cannot_be_machine_intro(
    tmp_path,
    monkeypatch,
) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )
    tokenizer = _Tokenizer(
        "结论：净化水是一组用于加工先进晶圆的高纯度流体材料。"
    )
    monkeypatch.setattr(
        advisor,
        "_load",
        lambda: (
            setattr(advisor, "model", _Model()),
            setattr(advisor, "tokenizer", tokenizer),
        ),
    )

    result = advisor.diagnose(text="净化水一共有几个等级")

    answer = result["diagnosis"]["answer"]
    assert "8 个标准等级" in answer
    assert "一级" in answer
    assert "八级" in answer
    assert "数据来源：" in answer
    assert "依据：" not in answer
    assert "下一步：" not in answer


def test_casual_chat_uses_the_same_model_without_wiki_hit(
    tmp_path,
    monkeypatch,
) -> None:
    empty_wiki = tmp_path / "empty.jsonl"
    empty_wiki.write_text("", encoding="utf-8")
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=empty_wiki,
        wiki_catalog_dir=tmp_path,
    )
    tokenizer = _Tokenizer("你好，今天聊两句")
    monkeypatch.setattr(
        advisor,
        "_load",
        lambda: (
            setattr(advisor, "model", _Model()),
            setattr(advisor, "tokenizer", tokenizer),
        ),
    )

    result = advisor.diagnose(text="你好，今天聊两句")

    assert result["mode"] == "casual"
    assert result["route"]["task_type"] == "casual"
    assert result["route"]["scan_ae"] is False
    assert result["diagnosis"]["answer"].startswith("你好，我在")
    assert result["diagnosis"]["answer"] != "你好，今天聊两句"


def test_obtain_question_is_planned_as_recipe() -> None:
    assert UnifiedGTNHAdvisor._plan_task_type("DTPF怎么获得") == "recipe"


def test_wiki_mismatch_forces_rethink(tmp_path, monkeypatch) -> None:
    advisor = UnifiedGTNHAdvisor(
        base_model_dir=tmp_path / "base",
        adapter_dir=tmp_path / "adapter",
        wiki_snapshot_path=_snapshot(tmp_path),
    )
    answer = (
        "结论：高压釜用于高压化学反应，需要水和能源，"
        "不能解决工业高炉烧得慢的问题。"
    )
    tokenizer = _Tokenizer(answer)
    monkeypatch.setattr(
        advisor,
        "_load",
        lambda: (
            setattr(advisor, "model", _Model()),
            setattr(advisor, "tokenizer", tokenizer),
        ),
    )

    result = advisor.diagnose(text="EBF烧太慢怎么办")

    assert result["route"]["wiki_verification"]["topic_mismatch"] is True
    assert result["route"]["single_model_generation"]["accepted"] is False
    assert all(
        item["wiki_verification_topic_mismatch"] is True
        for item in result["route"]["single_model_generation"]["attempts"]
    )


def test_simulator_does_not_import_legacy_runtime() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import scripts.qqbot_simulator; "
                "assert 'src.base_advisor.runtime' not in sys.modules; "
                "assert 'src.base_advisor.question_nlp' not in sys.modules"
            ),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr

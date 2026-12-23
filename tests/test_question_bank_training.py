from __future__ import annotations

import json

from scripts.build_question_bank_mixed_dataset import (
    _grounded_bank_message,
    _grounded_quick_fact_messages,
    _load_qq_high_quality,
    _qq_message,
    _split_qq_qa,
    _synthesized_reference,
    assign_nlp_label,
    stratified_split,
)
from scripts.package_base_situation_lora import (
    portable_local_path,
    sanitize_adapter_metrics,
    sanitized_dataset_manifest,
)


def _row(
    index: int,
    category: str,
    intent: str,
    question: str,
) -> dict[str, str]:
    return {
        "题号": str(index),
        "分类": category,
        "测试意图": intent,
        "测试问题": question,
        "适用上下文": "GTNH 2.9.0",
    }


def test_question_bank_labels_are_task_based_not_answer_based() -> None:
    assert (
        assign_nlp_label(_row(1, "机制知识", "解释", "EBF 为什么需要热量？"))
        == "mechanics"
    )
    assert (
        assign_nlp_label(_row(2, "机制知识", "提速", "EBF 怎么提速？"))
        == "process"
    )
    assert (
        assign_nlp_label(_row(3, "基地诊断", "诊断", "基地为什么老停电？"))
        == "planning"
    )
    assert (
        assign_nlp_label(_row(4, "背包与合成", "库存", "仓库里有多少钛？"))
        == "inventory"
    )
    assert (
        assign_nlp_label(
            _row(5, "背包与合成", "配平", "做机器还缺多少材料？")
        )
        == "mixed"
    )
    assert (
        assign_nlp_label(_row(6, "闲聊", "回应", "今天有点累。"))
        == "casual"
    )
    assert (
        assign_nlp_label(
            _row(7, "模拟玩家-机器物品", "实体", "EBF 是不是有电就够？")
        )
        == "mechanics"
    )
    assert (
        assign_nlp_label(
            _row(8, "模拟玩家-机器物品", "实体", "EBF 产量很低怎么办？")
        )
        == "process"
    )
    assert (
        assign_nlp_label(
            _row(9, "模拟玩家-机器物品", "实体", "做 EBF 最容易缺什么？")
        )
        == "mixed"
    )


def test_stratified_split_has_no_question_leakage() -> None:
    rows = []
    index = 1
    for category in ("机制知识", "基地诊断", "背包与合成", "闲聊"):
        for offset in range(20):
            rows.append(
                _row(
                    index,
                    category,
                    "测试",
                    f"{category}问题 {offset}",
                )
            )
            index += 1

    train, validation, test = stratified_split(rows)
    train_ids = {row["题号"] for row in train}
    validation_ids = {row["题号"] for row in validation}
    test_ids = {row["题号"] for row in test}

    assert len(train) + len(validation) + len(test) == len(rows)
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids
    assert len(test) == 0
    assert len(validation) == 4 * 4
    assert len(train) == 4 * 16


def test_qq_high_quality_filter_and_80_20_split(tmp_path) -> None:
    path = tmp_path / "high_quality.jsonl"
    rows = [
        {
            "id": str(index),
            "kind": "fact",
            "question": f"@[已匿名] 问题 {index}",
            "answer": (
                "@[已匿名] 不知道"
                if index == 9
                else f"@[已匿名] 回答 {index}"
            ),
        }
        for index in range(10)
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    filtered = _load_qq_high_quality(path)
    train, validation = _split_qq_qa(filtered)
    assert len(filtered) == 9
    assert len(validation) == 2
    assert len(train) == 7
    message = _qq_message(train[0])["messages"]
    assert message[1]["content"].startswith("问题")
    assert message[2]["content"].startswith("回答")


def test_packaged_dataset_manifest_removes_private_local_paths(tmp_path) -> None:
    source = tmp_path / "dataset_manifest.json"
    source.write_text(
        json.dumps(
            {
                "bank": r"C:\Users\private\question_bank.csv",
                "nlp": {
                    "directory": r"C:\Users\private\datasets\nlp",
                },
                "knowledge_lora": {
                    "directory": r"C:\Users\private\datasets\lora",
                    "qq_chat_source": (
                        r"outputs\qq_qa_dataset\high_quality.jsonl"
                    ),
                },
            }
        ),
        encoding="utf-8",
    )

    sanitized = json.loads(sanitized_dataset_manifest(source))

    assert sanitized["bank"] == "question_bank.csv"
    assert sanitized["nlp"]["directory"] == "datasets/question_bank_nlp_v1"
    assert (
        sanitized["knowledge_lora"]["qq_chat_source"]
        == "local_private_dataset_not_packaged"
    )
    assert sanitized["packaging_redaction"]["raw_chat_excluded"] is True
    assert r"C:\Users\private" not in json.dumps(sanitized)


def test_adapter_training_metrics_are_portable(tmp_path) -> None:
    metrics = tmp_path / "adapter" / "training_metrics.json"
    metrics.parent.mkdir()
    metrics.write_text(
        json.dumps(
            {
                "base_model": r"C:\Users\private\models\Qwen",
                "dataset_dir": (
                    r"C:\Users\private\datasets\gtnh_knowledge_v10_grounded"
                ),
                "resume_adapter": r"models\gtnh_knowledge_lora_v10",
            }
        ),
        encoding="utf-8",
    )

    sanitize_adapter_metrics(tmp_path)
    payload = json.loads(metrics.read_text(encoding="utf-8"))

    assert payload["dataset_dir"] == "datasets/gtnh_knowledge_v10_grounded"
    assert payload["resume_adapter"] == "models/gtnh_knowledge_lora_v10"
    assert payload["base_model"] == "models/Qwen"
    assert portable_local_path(r".cache\base_models\Qwen3") == (
        ".cache/base_models/Qwen3"
    )


def test_quick_fact_training_contains_evidence_to_answer_synthesis() -> None:
    fact = {
        "id": "ebf_process_speed",
        "names": ["工业高炉", "EBF"],
        "answer": (
            "EBF 先确认供电和维护，再提高可承受电压做有损超频；"
            "线圈用于满足炉温门槛，达到门槛后再考虑物理并行。"
        ),
        "answers": {
            "process": (
                "先查供电和维护；如果正常，再用可承受电压超频。"
                "因为线圈主要解决炉温门槛，所以它不是无条件提速。"
            )
        },
        "source": "test-wiki",
    }

    messages = _grounded_quick_fact_messages(fact)

    assert len(messages) == 2
    row = messages[0]
    assert row["kind"] == "grounded_quick_fact_synthesis"
    assert "已核对证据" in row["messages"][1]["content"]
    assert row["messages"][1]["content"] != row["messages"][2]["content"]
    assert "不要逐字复述" in row["messages"][0]["content"]


def test_question_bank_training_adds_structured_reasoning_target() -> None:
    row = _row(
        10,
        "机制知识",
        "提速",
        "EBF 烧得太慢怎么办？",
    )
    row["参考答案与判定要点"] = (
        "EBF 受炉温、供电和超频共同限制。"
        "线圈主要满足炉温门槛，不能代替供电。"
        "先确认能源和维护，再提高可承受电压超频。"
    )

    message = _grounded_bank_message(row)
    answer = message["messages"][2]["content"]

    assert message["kind"] == "grounded_question_bank_synthesis"
    assert "已核对证据" in message["messages"][1]["content"]
    assert answer.startswith("结论：")
    assert "\n依据：" in answer
    assert "\n下一步：" in answer
    assert "先确认能源和维护" in answer
    assert answer != row["参考答案与判定要点"]


def test_synthesized_reference_handles_evidence_without_sentences() -> None:
    answer = _synthesized_reference("先检查供电；再确认维护。")

    assert "结论：" in answer
    assert "依据：" in answer
    assert "下一步：" in answer


def test_synthesized_reference_removes_template_filler() -> None:
    answer = _synthesized_reference(
        "在HV阶段，真空冷冻机冷却热锭。"
        "先查供电和热材料输入。"
        "精确配方、数量或概率应以 GTNH 2.9.0 对应 NEI 和页面为准。"
        "场景：GTNH 2.9.0；模拟玩家；HV"
    )

    assert "精确配方" not in answer
    assert "场景：" not in answer
    assert "真空冷冻机" in answer

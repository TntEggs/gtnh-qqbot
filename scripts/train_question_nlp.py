"""Train the from-scratch question-purpose classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.question_nlp import (
    ACCESS_LABELS,
    DEFAULT_LABELS,
    HashTextClassifier,
    hash_tokens,
)


def read_bank_split(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item.get("text", "")).strip()
        label = str(item.get("label", "")).strip()
        if text and label in DEFAULT_LABELS:
            rows.append((text, label))
    return rows

ENTITIES = (
    "灵宝", "钛", "铌", "银", "金", "钇", "钨钢", "硅岩",
    "放热壁炉", "吸热冰箱", "离心中枢", "离心中枢-2737",
    "部件装配线", "巨型合金冶炼炉", "装配线", "聚变反应堆",
    "量子计算机", "鸿蒙之眼", "星门", "纳米锻炉", "碳纳米蜂群", "白中子",
    "真空冷冻机", "超净间", "蒸馏塔", "研究站", "太空电梯",
    "工业高炉", "电力高炉", "EBF", "高炉",
    "冰箱", "大冰箱", "Endothermic Fridge", "EnF",
    "Vacuum Freezer", "VF", "部装", "CoAL",
    "超维度等离子锻炉", "DTPF",
    "净化水线", "净水线", "净水厂", "Waterline", "WPP",
)

INVENTORY = (
    "家里有多少{}", "AE里还剩多少{}", "库存{}有多少", "{}库存多少",
    "仓库里的{}还剩多少", "存储的{}有多少", "查一下{}库存",
    "帮我看看{}还有多少", "当前{}存量多少", "现在有{}吗",
    "{}还剩几个", "{}够不够", "仓库存了多少{}", "AE里有没有{}",
)

MECHANICS = (
    "{}", "{}是什么", "{}要什么方块", "{}需要哪些方块",
    "{}有多少方块", "{}结构怎么搭", "{}的机制是什么",
    "{}并行多少", "{}最大并行", "{}要什么电压", "{}能源仓要求",
    "{}为什么停机", "{}怎么超频", "{}怎么预热",
)

PROCESS = (
    "{}烧太久了怎么办", "{}加工太慢怎么办", "{}处理太慢怎么办",
    "{}耗时太长怎么加速", "{}怎么缩短加工时间", "{}反应太慢怎么办",
    "{}运行太慢怎么提速", "{}预热太慢怎么办", "{}怎么提高加工速度",
    "{}单份耗时太长怎么办", "{}烧得慢怎么办", "{}烧东西太慢怎么办",
    "{}加工速度太慢怎么办", "{}怎样才能烧快点", "{}单次加工怎么提速",
    "{}烧得慢，怎么把速度提上来", "怎么给{}加速", "怎么让{}更快",
    "{}可以怎么提速", "给{}加速有什么办法",
)

RECIPE = (
    "{}怎么做", "{}怎么制作", "{}配方是什么", "{}怎么合成",
    "{}需要哪些材料", "{}怎么生产", "{}怎么来", "{}从哪获得",
    "{}的来源是什么", "{}在哪里挖",
)

MIXED = (
    "做{}还缺多少材料", "制作{}库存够吗", "生产{}还差什么",
    "合成{}需要的东西家里有多少", "要造{}当前材料够不够",
    "仓库里的钛做{}够吗", "做{}还缺哪些原料",
    "{}烧太慢，基地下一步怎么办", "{}烧得慢，基地该先扩产吗",
)

PLANNING = (
    "基地下一步做什么", "接下来应该先干什么", "现在基地瓶颈是什么",
    "产线卡住了怎么排查", "最近一直跳电怎么办", "没电了怎么办",
    "矿物处理线堵住了", "AE合成CPU全忙", "帮我规划下一台机器",
    "先扩矿物还是先补发电", "现在该推任务还是整理基地",
    "服务器很卡基地怎么排查", "机器一直吞原料怎么办",
    "输入正常但机器没有输出", "基地该先补什么", "我该怎么规划基地",
    "当前基地最影响产能的是什么", "接下来优先扩哪条产线",
    "基地现在适合继续扩产吗", "机器搭好了但一直不启动",
    "仓储不够用该怎么规划", "自动合成一直等材料",
    "新机器一开就停电", "主线和支线先做哪个",
    "基地应该集中建设还是分区", "现在该补机器还是补材料",
    "AE网络断断续续怎么排查", "服务器重启后产线没恢复",
    "帮我找出现在最大的瓶颈", "基地老是停机怎么优化",
    "现在产量突然下降怎么查", "仓库和产线怎么布局",
    "接下来先修供电还是先扩矿", "给我一个基地行动清单",
    "基地目前缺哪些关键能力", "现在应该继续推任务吗",
    "机器负载很低为什么", "产线输入正常但是没产物",
    "我该怎么减少基地停机", "现在先做哪个模块",
    "主电网过载了怎么办", "基地空间不够先扩哪边",
    "当前阶段下一步建设什么", "帮我根据基地现状排优先级",
)

CASUAL = (
    "你好", "最近怎么样", "今天有点累", "讲个笑话", "陪我聊会",
    "晚饭吃什么", "今天天气不错", "晚安", "早上好", "在吗",
    "我养了一只猫", "外面下雨了", "你叫什么名字", "好无聊",
    "午饭吃面还是米饭", "今天工作好忙", "最近睡不好",
    "周末去哪里玩", "有什么电影推荐", "你喜欢什么颜色",
    "这首歌真好听", "我刚到家", "准备睡觉了",
    "老板又让我加班", "今天心情不太好", "陪我聊聊天",
    "你平时喜欢做什么", "好饿啊", "我感冒了",
    "最近有点焦虑", "今天坐地铁人好多", "耳机好像坏了",
    "周末终于能休息", "我准备去洗澡", "刚才看到一只小狗",
    "这周过得真快", "晚饭吃点什么好", "我想休息一下",
    "谢谢你的建议", "哈哈这个太搞笑了", "待会见",
    "今天真冷", "外面太阳很大", "我买了一杯奶茶",
    "最近在追剧", "有什么歌推荐吗", "想出去散步",
    "你吃饭了吗", "我到家啦", "今天有点开心",
)

ACCESS_SOURCES = ("AE", "ME", "库存", "仓库", "基地库存", "存储系统")
NO_ACCESS_TEMPLATES = (
    "不读{source}",
    "不读取{source}",
    "不访问{source}",
    "不看{source}",
    "不要访问{source}",
    "别访问{source}",
    "别再访问{source}",
    "暂时别访问{source}",
    "别查{source}",
    "别读取{source}",
    "这次不要查{source}",
    "这次别从{source}里查",
    "无需读取{source}",
    "不需要访问{source}",
    "不用刷新{source}",
    "先别看{source}",
    "暂时不访问{source}",
    "跳过{source}",
    "略过{source}",
    "停止访问{source}",
    "关闭{source}查询",
    "不调用{source}",
    "不要连接{source}",
    "{source}先别查",
    "{source}不用刷新",
    "{source}暂时不读",
    "仅凭聊天，别读{source}",
    "只看聊天记录，不访问{source}",
    "这次评估基地不要看{source}",
    "别碰{source}",
    "现在不能读取{source}",
    "{source}读不了",
)
ACCESS_TEMPLATES = (
    "读取{source}",
    "访问{source}",
    "查看{source}",
    "查询{source}库存",
    "刷新{source}",
    "连接{source}",
    "使用{source}数据",
    "从{source}里查",
    "帮我看{source}",
    "读取{source}后评估当前基地",
    "查看{source}里还有多少材料",
    "刷新{source}再判断基地瓶颈",
)
ACCESS_TASK_SUFFIXES = (
    "评估当前基地情况",
    "根据聊天直接回答",
    "只看聊天记录",
    "然后规划下一步",
    "回答当前基地状态",
)
ACCESS_ONLY_ROWS = (
    "评估当前基地情况",
    "目前基地情况如何",
    "检查机器状态",
    "看看产线有没有堵塞",
    "基地下一步怎么发展",
    "家里有多少钛",
    "为什么不用读取AE也能回答",
)

HARD = (
    ("部件装配线有多少装配线外壳", "mechanics"),
    ("1台部件装配线需要多少外壳", "mechanics"),
    ("AE里还剩多少钇", "inventory"),
    ("库存银有多少", "inventory"),
    ("存储的金有多少", "inventory"),
    ("仓库那个银子还囤着多少", "inventory"),
    ("离心中枢要什么方块", "mechanics"),
    ("离心中枢", "mechanics"),
    ("灵宝怎么做", "recipe"),
    ("做灵宝还缺什么", "mixed"),
    ("UHV推荐怎么发电", "mechanics"),
    ("UHV怎么发电", "mechanics"),
    ("UHV发电用什么", "mechanics"),
    ("高炉烧东西太慢怎么办", "process"),
    ("EBF烧太慢怎么办", "process"),
    ("工业高炉烧得慢怎么提速", "process"),
    ("白中子高炉烧太慢怎么办", "process"),
    ("EBF烧太慢，基地下一步怎么办", "mixed"),
    ("怎么给冰箱加速", "process"),
    ("怎么让冰箱更快", "process"),
    ("大冰箱怎么提速", "process"),
    ("吸热冰箱怎么加速", "process"),
    ("部装烧太慢怎么办", "process"),
    ("DTPF加工太慢怎么办", "process"),
    ("净化水线", "mechanics"),
    ("净化水线是什么", "mechanics"),
    ("净化水线怎么提速", "process"),
)

STAGES = ("LV", "MV", "HV", "EV", "IV", "LuV", "ZPM", "UV", "UHV", "UEV", "UIV", "UMV", "UXV")

POWER_KNOWLEDGE = (
    "{}推荐怎么发电",
    "{}怎么发电",
    "{}发电用什么",
    "{}推荐什么发电",
    "{}阶段电力怎么解决",
    "{}的主线发电方式",
    "{}阶段用什么能源",
)


def build_rows() -> list[tuple[str, str]]:
    rows = []
    for entity in ENTITIES:
        rows.extend((text.format(entity), "inventory") for text in INVENTORY)
        rows.extend((text.format(entity), "mechanics") for text in MECHANICS)
        rows.extend((text.format(entity), "process") for text in PROCESS)
        rows.extend((text.format(entity), "recipe") for text in RECIPE)
        rows.extend((text.format(entity), "mixed") for text in MIXED)
    rows.extend((text, "planning") for text in PLANNING)
    rows.extend((text, "casual") for text in CASUAL)
    for stage in STAGES:
        rows.extend((text.format(stage), "mechanics") for text in POWER_KNOWLEDGE)
    rows.extend(HARD)
    return list(dict.fromkeys(rows))


def build_access_rows() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(text: str, label: str) -> None:
        item = (text, label)
        if item not in seen:
            seen.add(item)
            rows.append(item)

    for source in ACCESS_SOURCES:
        for template in NO_ACCESS_TEMPLATES:
            base = template.format(source=source)
            add(base, "no_access_ae")
            add(f"这次{base}", "no_access_ae")
            for suffix in ACCESS_TASK_SUFFIXES:
                add(f"{base}，{suffix}", "no_access_ae")
                add(f"{suffix}，{base}", "no_access_ae")
        for template in ACCESS_TEMPLATES:
            base = template.format(source=source)
            add(base, "access_ae")
            add(f"这次{base}", "access_ae")
            for suffix in ACCESS_TASK_SUFFIXES:
                add(f"{base}，{suffix}", "access_ae")
                add(f"{suffix}，{base}", "access_ae")
    for text in ACCESS_ONLY_ROWS:
        add(text, "access_ae")
    for text, _ in build_rows():
        add(text, "access_ae")
    return rows


def encode_batch(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    ids = []
    offsets = []
    for text in texts:
        offsets.append(len(ids))
        ids.extend(hash_tokens(text))
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


def split_rows(rows: list[tuple[str, str]]) -> tuple[list, list]:
    train, test = [], []
    for text, label in rows:
        bucket = int(hashlib.sha256(text.encode()).hexdigest()[:2], 16) % 10
        (test if bucket == 0 else train).append((text, label))
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "gtnh_question_nlp_v1.pt",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=ROOT / "models" / "gtnh_question_nlp_v1.metrics.json",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--question-bank-dir",
        type=Path,
        default=ROOT / "datasets" / "question_bank_nlp_v1",
    )
    args = parser.parse_args()

    rows = build_rows()
    synthetic_train, synthetic_test = split_rows(rows)
    bank_train = read_bank_split(args.question_bank_dir / "train.jsonl")
    bank_validation = read_bank_split(
        args.question_bank_dir / "validation.jsonl"
    )
    train = list(dict.fromkeys([*synthetic_train, *bank_train]))
    test = list(dict.fromkeys([*synthetic_test, *bank_validation]))
    random.Random(20261204).shuffle(train)
    labels = list(DEFAULT_LABELS)
    label_to_index = {label: index for index, label in enumerate(labels)}
    config = {
        "bucket_count": 65536,
        "embedding_dim": 64,
        "hidden_dim": 96,
    }
    model = HashTextClassifier(
        bucket_count=config["bucket_count"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        label_count=len(labels),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    task_counts = Counter(label for _, label in train)
    task_weights = torch.tensor(
        [
            len(train) / (len(labels) * task_counts[label])
            for label in labels
        ],
        dtype=torch.float32,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=task_weights)
    batch_size = 64
    for epoch in range(args.epochs):
        model.train()
        random.Random(20261205 + epoch).shuffle(train)
        total_loss = 0.0
        for start in range(0, len(train), batch_size):
            batch = train[start : start + batch_size]
            flat, offsets = encode_batch([text for text, _ in batch])
            targets = torch.tensor(
                [label_to_index[label] for _, label in batch],
                dtype=torch.long,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(flat, offsets), targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(total_loss / max(1, (len(train) + 63) // 64), 5),
                }
            ),
            flush=True,
        )

    domain_labels = ["casual", "gtnh"]
    domain_index = {label: index for index, label in enumerate(domain_labels)}
    domain_train = [
        (text, "casual" if label == "casual" else "gtnh")
        for text, label in train
    ]
    domain_test = [
        (text, "casual" if label == "casual" else "gtnh")
        for text, label in test
    ]
    domain_model = HashTextClassifier(
        bucket_count=config["bucket_count"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        label_count=len(domain_labels),
    )
    domain_optimizer = torch.optim.AdamW(
        domain_model.parameters(),
        lr=2e-3,
        weight_decay=1e-4,
    )
    domain_counts = Counter(label for _, label in domain_train)
    domain_weights_tensor = torch.tensor(
        [
            len(domain_train)
            / (len(domain_labels) * domain_counts[label])
            for label in domain_labels
        ],
        dtype=torch.float32,
    )
    domain_loss_fn = torch.nn.CrossEntropyLoss(weight=domain_weights_tensor)
    for epoch in range(args.epochs):
        domain_model.train()
        random.Random(20261206 + epoch).shuffle(domain_train)
        for start in range(0, len(domain_train), batch_size):
            batch = domain_train[start : start + batch_size]
            flat, offsets = encode_batch([text for text, _ in batch])
            targets = torch.tensor(
                [domain_index[label] for _, label in batch],
                dtype=torch.long,
            )
            domain_optimizer.zero_grad(set_to_none=True)
            loss = domain_loss_fn(domain_model(flat, offsets), targets)
            loss.backward()
            domain_optimizer.step()

    access_labels = list(ACCESS_LABELS)
    access_index = {
        label: index for index, label in enumerate(access_labels)
    }
    access_train, access_test = split_rows(build_access_rows())
    access_train.extend((text, "access_ae") for text, _ in bank_train)
    access_test.extend((text, "access_ae") for text, _ in bank_validation)
    access_train = list(dict.fromkeys(access_train))
    access_test = list(dict.fromkeys(access_test))
    random.Random(20261207).shuffle(access_train)
    access_model = HashTextClassifier(
        bucket_count=config["bucket_count"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        label_count=len(access_labels),
    )
    access_optimizer = torch.optim.AdamW(
        access_model.parameters(),
        lr=2e-3,
        weight_decay=1e-4,
    )
    access_counts = Counter(label for _, label in access_train)
    access_weights_tensor = torch.tensor(
        [
            len(access_train)
            / (len(access_labels) * access_counts[label])
            for label in access_labels
        ],
        dtype=torch.float32,
    )
    access_loss_fn = torch.nn.CrossEntropyLoss(
        weight=access_weights_tensor
    )
    for epoch in range(args.epochs):
        access_model.train()
        random.Random(20261208 + epoch).shuffle(access_train)
        for start in range(0, len(access_train), batch_size):
            batch = access_train[start : start + batch_size]
            flat, offsets = encode_batch([text for text, _ in batch])
            targets = torch.tensor(
                [access_index[label] for _, label in batch],
                dtype=torch.long,
            )
            access_optimizer.zero_grad(set_to_none=True)
            loss = access_loss_fn(access_model(flat, offsets), targets)
            loss.backward()
            access_optimizer.step()

    model.eval()
    domain_model.eval()
    access_model.eval()
    flat, offsets = encode_batch([text for text, _ in test])
    with torch.inference_mode():
        predictions = model(flat, offsets).argmax(dim=-1).tolist()
    expected = [label_to_index[label] for _, label in test]
    predicted_labels = [labels[index] for index in predictions]
    expected_labels = [labels[index] for index in expected]
    domain_flat, domain_offsets = encode_batch([text for text, _ in domain_test])
    with torch.inference_mode():
        domain_predictions = (
            domain_model(domain_flat, domain_offsets).argmax(dim=-1).tolist()
        )
    domain_expected = [
        domain_index[label] for _, label in domain_test
    ]
    domain_predicted_labels = [
        domain_labels[index] for index in domain_predictions
    ]
    domain_expected_labels = [
        domain_labels[index] for index in domain_expected
    ]
    access_flat, access_offsets = encode_batch(
        [text for text, _ in access_test]
    )
    with torch.inference_mode():
        access_predictions = (
            access_model(access_flat, access_offsets).argmax(dim=-1).tolist()
        )
    access_expected = [
        access_index[label] for _, label in access_test
    ]
    access_predicted_labels = [
        access_labels[index] for index in access_predictions
    ]
    access_expected_labels = [
        access_labels[index] for index in access_expected
    ]
    if bank_validation:
        bank_flat, bank_offsets = encode_batch(
            [text for text, _ in bank_validation]
        )
        with torch.inference_mode():
            bank_predictions = (
                model(bank_flat, bank_offsets).argmax(dim=-1).tolist()
            )
        bank_predicted_labels = [labels[index] for index in bank_predictions]
        bank_expected_labels = [label for _, label in bank_validation]
    else:
        bank_predicted_labels = []
        bank_expected_labels = []
    metrics = {
        "train_examples": len(train),
        "test_examples": len(test),
        "labels": labels,
        "label_counts": dict(Counter(label for _, label in train)),
        "accuracy": sum(a == b for a, b in zip(predicted_labels, expected_labels))
        / max(1, len(test)),
        "classification_report": classification_report(
            expected_labels,
            predicted_labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            expected_labels,
            predicted_labels,
            labels=labels,
        ).tolist(),
        "domain": {
            "labels": domain_labels,
            "accuracy": sum(
                left == right
                for left, right in zip(
                    domain_predicted_labels,
                    domain_expected_labels,
                )
            )
            / max(1, len(domain_test)),
            "classification_report": classification_report(
                domain_expected_labels,
                domain_predicted_labels,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                domain_expected_labels,
                domain_predicted_labels,
                labels=domain_labels,
            ).tolist(),
        },
        "access": {
            "labels": access_labels,
            "train_examples": len(access_train),
            "test_examples": len(access_test),
            "label_counts": dict(
                Counter(label for _, label in access_train)
            ),
            "accuracy": sum(
                left == right
                for left, right in zip(
                    access_predicted_labels,
                    access_expected_labels,
                )
            )
            / max(1, len(access_test)),
            "classification_report": classification_report(
                access_expected_labels,
                access_predicted_labels,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                access_expected_labels,
                access_predicted_labels,
                labels=access_labels,
            ).tolist(),
        },
        "question_bank_validation": {
            "examples": len(bank_validation),
            "accuracy": (
                sum(
                    left == right
                    for left, right in zip(
                        bank_predicted_labels,
                        bank_expected_labels,
                    )
                )
                / max(1, len(bank_validation))
            ),
            "classification_report": classification_report(
                bank_expected_labels,
                bank_predicted_labels,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                bank_expected_labels,
                bank_predicted_labels,
                labels=labels,
            ).tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "domain_state_dict": domain_model.state_dict(),
            "domain_labels": domain_labels,
            "access_state_dict": access_model.state_dict(),
            "access_labels": access_labels,
            "labels": labels,
            "config": config,
            "metrics": metrics,
        },
        args.output,
    )
    args.metrics.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

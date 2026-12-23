"""Train compact semantic route and GTNH-intent heads."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.semantic_router import SemanticIntentRouter  # noqa: E402

ENTITIES = (
    "灵宝",
    "钛",
    "碳纳米蜂群",
    "放热壁炉",
    "吸热冰箱",
    "聚变反应堆",
    "大型化学反应釜",
    "装配线",
    "量子计算机",
    "鸿蒙之眼",
    "星门",
    "纳米锻炉",
    "工业高炉",
    "虚空采矿场",
    "太空电梯",
    "等离子涡轮",
    "兰波顿超级电容器",
    "超导线圈",
    "XX-77超导线圈",
    "奥术工作台",
    "超净间",
    "蒸馏塔",
    "真空冷冻机",
    "研究站",
    "部件装配线",
    "极限内燃发电机",
    "大型热交换机",
    "巨型合金冶炼炉",
    "离心中枢",
    "离心中枢-2737",
    "部件装配线",
    "光学电路",
    "太阳能塔",
    "液态氟化钍反应堆",
    "铌",
    "钨钢",
    "硅岩",
    "镅等离子体",
    "核聚变反应堆",
    "无线激光能源仓",
    "多方块主机",
    "高压蒸汽轮机",
    "大型等离子体涡轮",
    "铱",
    "铂",
)

OBJECTIVE_TEMPLATES = (
    "{}怎么做",
    "{}怎么来",
    "{}从哪里获得",
    "{}的来源是什么",
    "{}怎么生产",
    "{}要什么电压",
    "{}需要多少EU/t",
    "{}最大并行多少",
    "{}并行上限是多少",
    "{}要多少方块",
    "{}需要什么方块",
    "{}需要哪些方块",
    "{}的结构是什么",
    "{}怎么搭",
    "{}的机制是什么",
    "{}为什么停机",
    "{}怎么超频",
    "{}有什么用",
    "{}需要哪些材料",
    "{}的配方是什么",
    "{}怎么用",
    "{}全息投影有几层",
    "{}能源仓有什么要求",
)

SUBJECTIVE_TEMPLATES = (
    "我现在缺{}，接下来怎么解决",
    "基地现在缺{}，应该先做什么",
    "我的{}不够用了怎么办",
    "当前基地{}有多少",
    "AE里还有多少{}",
    "接下来我该做什么",
    "基地下一步先做什么",
    "我现在的产线卡住了",
    "服务器出问题了怎么处理",
    "当前机器为什么停机",
    "我的基地目前缺什么",
    "这个库存够不够继续生产",
    "该怎么规划下一台多方块",
    "刚登录发现基地停电了怎么办",
    "现在机器一直吞原料怎么排查",
    "帮我看看当前基地的瓶颈",
    "AE网络里某种材料快没了",
    "这次调用需要扫描一下我的库存",
)

CASUAL_TEXTS = (
    "今天有点累",
    "你好，最近怎么样",
    "讲个笑话",
    "帮我想想晚饭吃什么",
    "今天天气真不错",
    "我周末想出去玩",
    "你觉得这部电影怎么样",
    "晚安，明天再聊",
    "早上好",
    "在吗",
    "今天吃什么好",
    "我有点困了",
    "随便聊聊吧",
    "你平时喜欢做什么",
    "最近工作好忙",
    "心情不太好",
    "有什么好玩的游戏推荐",
    "我想休息一下",
    "午饭吃面还是吃饭",
    "你叫什么名字",
    "谢谢你帮我",
    "哈哈这个好笑",
    "待会儿见",
    "今天不想动",
    "外面下雨了",
    "陪我聊会儿",
    "你吃饭了吗",
    "我最近睡不好",
    "周末怎么安排",
    "有什么歌推荐",
    "我想去散步",
    "今天真冷",
    "晚上吃什么好",
    "好无聊啊",
    "老板又加班了",
    "我养了一只猫",
    "你喜欢什么颜色",
    "想去旅游",
    "最近在追剧",
    "今天开心吗",
    "周末一起玩",
    "给我讲个故事",
    "我到家了",
    "准备睡觉了",
    "这周过得真快",
    "早上吃什么",
    "好饿啊",
    "我感冒了",
    "怎么办好焦虑",
    "没什么事随便说说",
    "刚才看到一只很可爱的小狗",
    "今天坐地铁人好多",
    "我准备去洗澡了",
    "耳机好像坏了",
    "这个周末终于能休息",
)

GENERIC_OBJECTIVE = (
    "某种材料怎么来",
    "某种材料从哪里获得",
    "这个物品怎么做",
    "这个配方怎么合成",
    "某台机器要多少方块",
    "某台机器的结构需要多少方块",
    "这台机器需要哪些结构方块",
    "某种机器要什么电压",
    "某个配方需要多少EU/t",
    "这台机器最大并行多少",
    "某个多方块的机制是什么",
    "这种材料的主要用途是什么",
    "一个设备的结构方块数量是多少",
    "这个机器怎么启动",
)

INTENT_TEMPLATES = {
    "parallel": (
        "{}并行多少",
        "{}最大并行是多少",
        "{}的并行上限",
        "{}批处理上限多少",
        "{}同时能处理多少个配方",
        "{}满热后的并行数量",
        "{}最多能并行处理几次",
    ),
    "structure": (
        "{}要多少方块",
        "{}需要什么方块",
        "{}需要哪些方块",
        "{}的结构是什么",
        "{}怎么搭",
        "{}全息投影有几层",
        "{}的结构方块数量",
    ),
    "voltage": (
        "{}要什么电压",
        "{}需要多少EU/t",
        "{}能源仓要求",
        "{}的电压等级",
        "{}供电要求",
        "{}多大功率",
        "{}的能源仓最低是什么",
    ),
    "recipe": (
        "{}怎么做",
        "{}如何制作",
        "{}配方是什么",
        "{}怎么合成",
        "{}需要哪些材料",
        "{}怎么生产",
        "{}的制作流程",
    ),
    "source": (
        "{}怎么来",
        "{}从哪里获得",
        "{}的来源是什么",
        "{}怎么获得",
        "{}在哪里挖",
        "{}如何采集",
        "{}的原料从哪来",
    ),
    "mechanics": (
        "{}的机制是什么",
        "{}的原理是什么",
        "{}为什么停机",
        "{}怎么超频",
        "{}怎么用",
        "{}需要注意什么",
        "{}怎么预热或启动",
    ),
}

TASK_TEMPLATES = {
    "mechanics": (
        "{}要什么电压",
        "{}并行上限是多少",
        "{}结构需要多少方块",
        "{}的机制是什么",
        "{}为什么停机",
        "{}怎么超频",
    ),
    "recipe": (
        "{}怎么做",
        "{}怎么来",
        "{}的配方是什么",
        "{}怎么合成",
        "{}的来源是什么",
        "{}怎么生产",
    ),
    "inventory": (
        "家里有多少{}",
        "AE里{}还有多少",
        "仓库里的{}还剩多少",
        "基地仓库{}剩多少",
        "库存里{}有多少",
        "{}库存多少",
        "看看{}库存",
        "当前还有多少{}",
        "家里有没有{}",
        "{}还有没有",
    ),
    "planning": (
        "基地下一步做什么",
        "现在机器一直跳电怎么办",
        "接下来该先做什么",
        "帮我看看当前基地瓶颈",
        "当前产线卡住了怎么办",
        "服务器出问题了怎么处理",
    ),
    "mixed": (
        "做{}还缺多少材料",
        "合成{}需要什么，库存够吗",
        "生产{}还差什么",
        "要造{}当前材料够不够",
        "制作{}的原料家里有多少",
        "扩建{}产线还缺什么",
    ),
}

PLANNING_TEXTS = (
    "基地下一步做什么",
    "接下来我该先做什么",
    "现在基地最大的瓶颈是什么",
    "帮我看看当前产线哪里卡住了",
    "矿物处理线一直堵怎么排查",
    "AE合成CPU全忙怎么办",
    "现在总是跳电先查什么",
    "基地突然停产了怎么处理",
    "最近机器一直吞原料怎么办",
    "我要进入EV，下一步该准备什么",
    "现在到HV了，基地该补什么",
    "产线输入正常但输出没有东西",
    "服务器很卡，基地哪些地方可能有问题",
    "我的基地目前缺什么材料",
    "仓库和产线怎么规划比较合理",
    "发电还有余量但机器不工作",
    "新机器一启动就停电",
    "AE网络断断续续怎么办",
    "自动合成一直等材料",
    "先扩矿物处理还是先补发电",
    "主线和支线现在先做哪个",
    "基地应该集中建设还是分区",
    "当前阶段需要先补哪些机器",
    "现在该做采矿还是先升级机器",
    "帮我找出现在最影响产能的环节",
    "机器停机后原料被吞了",
    "怎么判断是缺电还是缺原料",
    "最近产量突然下降怎么查",
    "基地扩建应该先动哪一块",
    "服务器重启后产线没恢复",
    "AE里的样板和产线对不上",
    "接下来优先补库存还是扩产",
    "现在该继续推任务还是整理基地",
    "机器都搭好了但一直不启动",
    "主电网和机器供电怎么排查",
    "如何减少基地停机",
    "下一步是补电路板还是补矿",
    "当前基地有什么明显短板",
    "基地现状适合继续扩产吗",
    "帮我把下一步规划成任务清单",
)


def split_entities() -> tuple[list[str], list[str]]:
    values = list(ENTITIES)
    random.Random(20261203).shuffle(values)
    holdout = max(4, len(values) // 5)
    return values[holdout:], values[:holdout]


def build_route_rows(
    train_entities: list[str],
    test_entities: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    train: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    for split, entities in ((train, train_entities), (test, test_entities)):
        for entity in entities:
            split.extend(
                (template.format(entity), "objective")
                for template in OBJECTIVE_TEMPLATES
            )
            split.extend(
                (template.format(entity), "subjective")
                for template in SUBJECTIVE_TEMPLATES
            )
    train.extend((text, "objective") for text in GENERIC_OBJECTIVE)
    casual = list(CASUAL_TEXTS)
    random.Random(20261204).shuffle(casual)
    casual_holdout = max(8, len(casual) // 5)
    train.extend((text, "casual") for text in casual[casual_holdout:])
    test.extend((text, "casual") for text in casual[:casual_holdout])
    return train, test


def build_intent_rows(
    train_entities: list[str],
    test_entities: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    train: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    for split, entities in ((train, train_entities), (test, test_entities)):
        for entity in entities:
            for label, templates in INTENT_TEMPLATES.items():
                split.extend(
                    (template.format(entity), label) for template in templates
                )
    return train, test


def build_task_rows(
    train_entities: list[str],
    test_entities: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    train: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    for split, entities in ((train, train_entities), (test, test_entities)):
        for entity in entities:
            for label in ("mechanics", "recipe", "inventory", "mixed"):
                split.extend(
                    (template.format(entity), label)
                    for template in TASK_TEMPLATES[label]
                )
            split.extend(
                (text, "mechanics")
                for text in (
                    entity,
                    f"{entity}是什么",
                    f"介绍一下{entity}",
                    f"{entity}的资料",
                    f"查一下{entity}",
                )
            )
    planning = list(PLANNING_TEXTS)
    random.Random(20261206).shuffle(planning)
    planning_holdout = max(8, len(planning) // 5)
    train.extend((text, "planning") for text in planning[planning_holdout:])
    test.extend((text, "planning") for text in planning[:planning_holdout])
    casual = list(CASUAL_TEXTS)
    random.Random(20261205).shuffle(casual)
    casual_holdout = max(8, len(casual) // 5)
    train.extend((text, "casual") for text in casual[casual_holdout:])
    test.extend((text, "casual") for text in casual[:casual_holdout])
    return train, test


def encode_all(
    router: SemanticIntentRouter,
    rows: list[tuple[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    vectors = router._embed_many([text for text, _ in rows])
    labels = np.asarray([label for _, label in rows])
    return vectors.float().cpu().numpy(), labels


def fit_head(
    train_rows: list[tuple[str, str]],
    test_rows: list[tuple[str, str]],
    router: SemanticIntentRouter,
) -> tuple[LogisticRegression, dict[str, object]]:
    train_x, train_y = encode_all(router, train_rows)
    test_x, test_y = encode_all(router, test_rows)
    model = LogisticRegression(
        max_iter=4000,
        C=4.0,
        class_weight="balanced",
    ).fit(train_x, train_y)
    predictions = model.predict(test_x)
    metrics = {
        "train_examples": len(train_rows),
        "test_examples": len(test_rows),
        "accuracy": float(accuracy_score(test_y, predictions)),
        "report": classification_report(
            test_y,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "gtnh_semantic_router_v1.npz",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=ROOT / "models" / "gtnh_semantic_router_v1.metrics.json",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map={"": str(device)},
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).eval()
    router = SemanticIntentRouter(model, tokenizer, device)

    train_entities, test_entities = split_entities()
    route_train, route_test = build_route_rows(train_entities, test_entities)
    intent_train, intent_test = build_intent_rows(train_entities, test_entities)
    task_train, task_test = build_task_rows(train_entities, test_entities)
    route_model, route_metrics = fit_head(route_train, route_test, router)
    intent_model, intent_metrics = fit_head(intent_train, intent_test, router)
    task_model, task_metrics = fit_head(task_train, task_test, router)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        route_classes=route_model.classes_,
        route_weights=route_model.coef_.astype("float32"),
        route_bias=route_model.intercept_.astype("float32"),
        intent_classes=intent_model.classes_,
        intent_weights=intent_model.coef_.astype("float32"),
        intent_bias=intent_model.intercept_.astype("float32"),
        task_classes=task_model.classes_,
        task_weights=task_model.coef_.astype("float32"),
        task_bias=task_model.intercept_.astype("float32"),
    )
    metrics = {
        "schema": "gtnh_semantic_router.v1",
        "base_model": str(args.base_model),
        "routing": "embedding_linear_head",
        "keyword_rules": False,
        "route": route_metrics,
        "intent": intent_metrics,
        "task": task_metrics,
        "train_entities": train_entities,
        "test_entities": test_entities,
        "output": str(args.output),
    }
    args.metrics_output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Build the GTNH base-situation LoRA instruction dataset.

The generated examples teach the model to synthesize two live evidence sources:

* the read-only AE inventory service;
* the chat/image recognition services.

GTNH mechanics are included only as a static versioned constraint. The training
contract explicitly marks the detailed GTNH explanation service as not called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.inventory_api import InventoryService  # noqa: E402
from src.integrations.ae_inventory import AEInventoryClient, AESourceError  # noqa: E402

DEFAULT_OUTPUT = ROOT / "datasets" / "base_situation_lora"
DEFAULT_CHAT_DATASET = (
    ROOT / "datasets" / "gtnh_qq_REDACTED_QQ_GROUP_binary" / "train.jsonl"
)
STATIC_DOCUMENTS = (
    ROOT / "docs" / "knowledge" / "gtnh_power_generation_by_stage.md",
    ROOT / "docs" / "gtnh-2.9.0-large-machines-mechanics.md",
)
QUICK_FACTS_PATH = ROOT / "knowledge" / "gtnh_quick_facts.json"

SYSTEM_PROMPT = """你是 GTNH 基地诊断 LoRA。运行时会在每次调用前强制刷新 AE 库存和聊天/图片识别；GTNH 详解只在静态约束中出现，不重新调用。只根据本轮 base_observation 作答，不编造未观测到的机器、库存、配方或玩家进度。输出一个 JSON 对象，字段必须包含 diagnosis、top_bottleneck、priority_action、next_checks、do_not_do；证据不足时明确降级并给出最少补采项。"""

OBJECTIVE_SYSTEM_PROMPT = """你是 GTNH 客观知识问答模型。当前问题是客观机制、方块、电压、配方或产量问题，禁止扫描个人 AE 库存。只依据本轮提供的本地知识卡或 Wiki 证据回答；证据不足时明确说未找到，并指出需要补充的机器全名、版本或 Wiki 页面。输出 JSON，包含 answer、sources、diagnosis、priority_action、next_checks、do_not_do。"""

CATEGORY_PROFILES: dict[str, dict[str, Any]] = {
    "power": {
        "stage": "EV",
        "keywords": ["电", "断电", "跳电", "发电", "能源", "储能", "电网", "供电", "耗电"],
        "bottleneck": "供电稳定性不足，基地扩张会继续触发跳电或停机。",
        "action": "先做 15 分钟峰值功率审计，再隔离非关键产线的能源仓。",
        "checks": ["统计关键产线峰值耗电", "检查能源仓与导线等级", "确认是否存在维护问题或未绝缘线缆"],
        "avoid": ["不要直接增加并行", "不要在未确认峰值前扩建高耗能产线"],
        "requirements": [
            {"query": "氖", "required": 100000, "unit": "mB"},
        ],
    },
    "ore": {
        "stage": "HV",
        "keywords": ["矿", "粉碎", "洗矿", "离心", "研磨", "矿石", "副产", "大矿机", "采矿"],
        "bottleneck": "矿物处理链的输入或副产物吞吐不连续，当前扩产会先堵在中间环节。",
        "action": "先检查输入缓存和副产物去向，再决定增加矿物处理并行或超频。",
        "checks": ["检查输入总线是否断料", "检查副产物输出是否堵塞", "检查粉碎、洗矿、离心上下游速率"],
        "avoid": ["不要在副产物未处理时继续扩容", "不要用高电压超频掩盖输入不足"],
        "requirements": [
            {"query": "洗净矿石", "required": 64, "unit": "item"},
            {"query": "粉碎矿石", "required": 64, "unit": "item"},
        ],
    },
    "ae": {
        "stage": "EV",
        "keywords": ["ae", "me", "样板", "自动合成", "合成终端", "存储", "线缆", "频道", "子网"],
        "bottleneck": "AE 自动化的瓶颈可能来自样板、频道或存储优先级，而不是单纯缺算力。",
        "action": "先用一次小批量自动合成验证样板、原料和输出路径，再修正第一个断点。",
        "checks": ["测试一个已知可合成样板", "检查样板原料与输出槽", "检查频道、存储优先级和子网隔离"],
        "avoid": ["不要一次重做整套 AE 网络", "不要把普通库存误判为可自动合成"],
        "requirements": [
            {"query": "处理器", "required": 16, "unit": "item"},
            {"query": "玻璃板", "required": 64, "unit": "item"},
        ],
    },
    "chemistry": {
        "stage": "HV",
        "keywords": ["化工", "反应", "酸", "液体", "苯", "塑料", "聚合物", "蒸馏", "电解"],
        "bottleneck": "化工线的上游原料或液体缓存先达到瓶颈，继续加机器不会提高有效产出。",
        "action": "先锁定首个断供原料并补足缓存，再评估是否需要增加反应釜并行。",
        "checks": ["检查目标液体库存", "检查原料输入与输出仓", "检查副产物和回流是否堵塞"],
        "avoid": ["不要在原料断供时加反应釜", "不要把普通库存当成可自动合成"],
        "requirements": [
            {"query": "苯", "required": 10000, "unit": "mB"},
            {"query": "硫酸", "required": 4000, "unit": "mB"},
        ],
    },
    "assembly": {
        "stage": "IV",
        "keywords": ["装配", "装配线", "电路", "处理器", "贴片", "主板", "LuV", "IV"],
        "bottleneck": "高阶装配的断点更可能来自前置电路或编程材料，而不是装配线本身。",
        "action": "先补齐目标电路的低一级材料缺口，再用最小批量跑通装配线。",
        "checks": ["反查目标电路前置", "检查各输入总线是否为同一配方", "检查装配线电压和功率余量"],
        "avoid": ["不要先堆并行", "不要在输入混合时强行启动装配线"],
        "requirements": [
            {"query": "处理器", "required": 32, "unit": "item"},
            {"query": "聚乙烯", "required": 4000, "unit": "mB"},
        ],
    },
    "maintenance": {
        "stage": "EV",
        "keywords": ["维护", "故障", "停机", "不启动", "坏", "卡住", "报错", "没输出"],
        "bottleneck": "机器或产线存在明确的运行故障；在故障未消除前追加产能只会放大损失。",
        "action": "先检查维护仓、供电和输出堵塞，再做一次单配方灰度运行。",
        "checks": ["读取维护仓状态", "确认能源仓未跳电", "确认输出未满且输入未串配方"],
        "avoid": ["不要在故障时堆料", "不要假设机器会自动返还中止配方原料"],
        "requirements": [],
    },
    "logistics": {
        "stage": "IV",
        "keywords": ["物流", "管道", "传送带", "机械臂", "覆盖板", "堵塞", "运输", "输出"],
        "bottleneck": "物流链存在单点堵塞，上游机器空转或下游长期缺料是同一问题的两端。",
        "action": "先定位第一个满仓输出和第一个空输入，再调整优先级或增加隔离。",
        "checks": ["检查输出缓存", "检查过滤器与优先级", "检查高价值副产物是否误入通用处理链"],
        "avoid": ["不要先加机器", "不要用更快的管道掩盖下游满仓"],
        "requirements": [],
    },
    "space": {
        "stage": "HV",
        "keywords": ["火箭", "太空", "月球", "私人维度", "星门", "宇航", "高炉"],
        "bottleneck": "太空/私人维度前置与基地供电、材料和自动化支撑仍需确认。",
        "action": "先确认下一阶段硬前置和一次性材料清单，再安排基地产能。",
        "checks": ["核对下一阶段任务前置", "计算一次性材料需求", "检查发射与维持供电冗余"],
        "avoid": ["不要只按最终产物备料", "不要忽略维持系统的持续耗电"],
        "requirements": [
            {"query": "钛", "required": 64, "unit": "item"},
            {"query": "电路", "required": 16, "unit": "item"},
        ],
    },
    "general": {
        "stage": "unknown",
        "keywords": ["基地", "下一步", "卡关", "进度", "优先", "怎么发展"],
        "bottleneck": "当前聊天信号不足以唯一确定卡点，需要 AE 缺口和机器状态共同确认。",
        "action": "先列出当前最重要的一个目标，并用 AE 查询它的直接配方和两级前置。",
        "checks": ["明确当前阶段与目标产物", "查询目标直接配方", "检查最终目标的两级原料缺口"],
        "avoid": ["不要同时推进多个大产线", "不要在目标不明确时随机扩建"],
        "requirements": [],
    },
}

QUERY_VARIANTS = {
    "power": ["帮我看基地供电下一步", "最近老跳电，先补什么", "基地耗电上来了，怎么稳"],
    "ore": ["矿石处理现在该扩哪里", "矿物线老堵，下一步做啥", "背包和 AE 里矿不少，但产线没效率"],
    "ae": ["AE 自动合成哪里有问题", "基地下一步先修 AE 吗", "帮我判断样板和库存断点"],
    "chemistry": ["化工线应该先补什么", "家里缺苯，怎么排优先级", "液体原料不够时先做哪条线"],
    "assembly": ["装配线卡住了下一步", "高阶电路应该先补哪个前置", "现在适合开装配线吗"],
    "maintenance": ["机器不启动先查什么", "产线没输出，帮我排故障", "基地有机器报错，下一步"],
    "logistics": ["基地物流堵了先改哪", "输出仓满了但下游缺料", "管道和仓储怎么排优先级"],
    "space": ["私人维度和火箭前置怎么排", "太空阶段基地要先准备什么", "下一阶段一次性材料怎么备"],
    "general": ["根据当前基地情况给下一步", "帮我做基地优先级诊断", "现在最该推进什么"],
    "degraded": ["服务有项不可用时还能怎么判断", "如果 AE 没刷新，基地下一步怎么排", "聊天信号很弱，帮我保守诊断"],
}

_STRUCTURED = re.compile(r"\[(?:text|reply|mixed|media_placeholder|image|video|file|audio|contact|unknown|无内容)\]", re.I)
_MEDIA_FILE = re.compile(r"\b[0-9A-F]{8,}(?:\.(?:png|jpe?g|gif|webp|mp4))?\b", re.I)
_AT_OR_QQ = re.compile(r"@\S+|(?<!\d)\d{6,12}(?!\d)")
_SPACE = re.compile(r"\s+")


def clean_chat_text(value: str) -> str:
    text = _STRUCTURED.sub(" ", value)
    text = _MEDIA_FILE.sub(" ", text)
    text = _AT_OR_QQ.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    if len(text) > 120:
        text = text[:120].rstrip() + "..."
    return text


def classify_seed(text: str) -> str:
    lowered = text.casefold()
    for category in (
        "power",
        "ore",
        "ae",
        "chemistry",
        "assembly",
        "maintenance",
        "logistics",
        "space",
    ):
        if any(keyword.casefold() in lowered for keyword in CATEGORY_PROFILES[category]["keywords"]):
            return category
    return "general"


def load_chat_seeds(dataset_path: Path, *, limit: int = 12) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("label") != "gtnh_server_issue":
                continue
            if row.get("confidence") == "low":
                continue
            text = clean_chat_text(str(row.get("text", "")))
            if len(text) < 6 or text in seen or text in {"[无内容]", "[unknown]"}:
                continue
            seen.add(text)
            category = classify_seed(text)
            if len(grouped[category]) < limit:
                grouped[category].append(text)
    return grouped


def load_static_documents(paths: tuple[Path, ...]) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        sections: list[dict[str, Any]] = []
        heading = ""
        body: list[str] = []

        def flush() -> None:
            if heading:
                facts = []
                for line in body:
                    value = line.strip()
                    if not value.startswith("- "):
                        continue
                    value = re.sub(r"^-\s+", "", value)
                    value = value.replace("**", "")
                    if len(value) < 4:
                        continue
                    facts.append(value[:180])
                if facts:
                    sections.append({"heading": heading, "facts": facts})

        for line in text.splitlines():
            if line.startswith("## ") and not line.startswith("### "):
                flush()
                heading = line[3:].strip()
                body = []
            elif heading:
                body.append(line)
        flush()
        documents.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sections": sections,
            }
        )
    return documents


def knowledge_meta(documents: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"path": document["path"], "sha256": document["sha256"]}
        for document in documents
    ]


def load_quick_facts() -> list[dict[str, Any]]:
    if not QUICK_FACTS_PATH.is_file():
        return []
    payload = json.loads(QUICK_FACTS_PATH.read_text(encoding="utf-8"))
    return [item for item in payload.get("facts", []) if isinstance(item, dict)]


def make_objective_fact_record(fact: dict[str, Any], query: str) -> dict[str, Any]:
    answer_text = str(fact["answer"])
    sources = [str(fact.get("source", "knowledge/gtnh_quick_facts.json"))]
    answer = {
        "answer": answer_text,
        "sources": sources,
        "diagnosis": {
            "stage_hint": "knowledge",
            "summary": answer_text,
            "confidence": 0.95,
        },
        "top_bottleneck": {
            "category": "objective_knowledge",
            "evidence": sources,
            "missing_services": [],
        },
        "priority_action": {
            "action": "直接使用知识卡事实回答，不需要扫描个人库存。",
            "why": "这是客观机制或机器参数问题。",
            "material_gaps": [],
            "fallback": "若版本不同，用 NEI 或对应 Wiki 页面复核。",
        },
        "next_checks": ["核对机器全名", "核对 GTNH 版本"],
        "do_not_do": ["不要扫描 AE", "不要虚构玩家当前库存或机器状态"],
    }
    user_content = (
        f"客观问题：{query}\n"
        "LOCAL_KNOWLEDGE\n"
        + json.dumps(fact, ensure_ascii=False, separators=(",", ":"))
    )
    return {
        "id": hashlib.sha256(user_content.encode("utf-8")).hexdigest()[:20],
        "sources": sources,
        "kind": "objective_knowledge",
        "question_type": "objective",
        "messages": [
            {"role": "system", "content": OBJECTIVE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def objective_questions(fact: dict[str, Any]) -> list[str]:
    fixed = {
        "exothermic_hearth_parallel": [
            "放热壁炉并行多少？",
            "放热壁炉最大并行是多少？",
            "Exothermic Hearth 满热后有多少并行？",
        ],
        "endothermic_fridge_parallel": [
            "吸热冰箱要什么方块？",
            "吸热冰箱的结构方块有哪些？",
            "吸热冰箱并行多少？",
        ],
        "carbon_nanite_voltage": [
            "碳纳米蜂群要什么电压？",
            "碳纳米要什么电压？",
            "纳米锻炉有最低电压要求吗？",
        ],
    }
    if fact.get("id") in fixed:
        return fixed[str(fact["id"])]
    name = str((fact.get("names") or ["该机器"])[0])
    return [f"{name}的机制是什么？"]


def make_knowledge_record(document: dict[str, Any], section: dict[str, Any]) -> dict[str, Any]:
    facts = section["facts"][:6]
    card = {
        "source": document["path"],
        "source_sha256": document["sha256"],
        "heading": section["heading"],
        "facts": facts,
        "usage": "客观知识卡；不扫描个人 AE 库存，不把静态事实写成玩家当前状态。",
    }
    answer_text = " ".join(facts[:4])
    answer = {
        "answer": answer_text,
        "sources": [document["path"], section["heading"]],
        "diagnosis": {
            "stage_hint": "static_rule",
            "summary": facts[0],
            "confidence": 0.9,
        },
        "top_bottleneck": {
            "category": "static_knowledge",
            "evidence": [
                f"static_doc={document['path']}#{section['heading']}",
                f"sha256={document['sha256'][:16]}",
                "gtnh_detail_called=false",
            ],
            "missing_services": [],
        },
        "priority_action": {
            "action": (
                "把知识卡第一条作为硬检查门槛；确认通过后，再处理下一条。"
                if len(facts) == 1
                else f"先验证：{facts[1]}"
            ),
            "why": "静态知识只决定检查顺序，不能替代本轮 AE 库存、聊天和图片观测。",
            "material_gaps": [],
            "fallback": "知识卡没有给出具体配方数值时，停止猜测并查对应 GTNH 2.9 数据或 NEI。",
        },
        "next_checks": facts[:3],
        "do_not_do": [
            "不要把静态文档中的示例数字当作本轮实时库存。",
            facts[-1] if len(facts) > 1 else "不要在没有观测证据时断言机器已故障。",
        ],
    }
    user_content = (
        "请仅根据下面的本地知识卡回答客观 GTNH 问题；不得扫描或虚构 AE 库存。"
        "\nKNOWLEDGE_CARD\n"
        + json.dumps(card, ensure_ascii=False, separators=(",", ":"))
    )
    return {
        "id": hashlib.sha256(user_content.encode("utf-8")).hexdigest()[:20],
        "sources": [document["path"]],
        "kind": "static_knowledge",
        "messages": [
            {"role": "system", "content": OBJECTIVE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def capture_ae_snapshot(output_dir: Path) -> dict[str, Any]:
    service = InventoryService(AEInventoryClient())
    try:
        snapshot = service.snapshot(refresh=True)
    except AESourceError as error:
        payload = {
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "available": False,
            "error": str(error),
            "summary": {},
            "samples": {"items": [], "fluids": [], "craftables": []},
        }
    else:
        items = [record.to_dict() for record in snapshot.items]
        fluids = [record.to_dict() for record in snapshot.fluids]
        craftables = [record.to_dict() for record in snapshot.craftables]
        interesting = [
            item
            for item in items
            if any(
                token in str(item.get("display_name", "")).casefold()
                for token in ("电路", "处理器", "钢板", "钛", "铝", "玻璃", "石粉", "青金石")
            )
        ]
        payload = {
            "captured_at": snapshot.fetched_at,
            "available": True,
            "source": snapshot.source_url,
            "summary": snapshot.summary_dict(),
            "samples": {
                "items": interesting[:12] or items[:8],
                "fluids": fluids[:8],
                "craftables": craftables[:12],
            },
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "ae_snapshot_capture.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _sample_inventory(profile: dict[str, Any], ae: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    samples = ae.get("samples", {})
    candidate_items = list(samples.get("items", []))
    candidate_fluids = list(samples.get("fluids", []))
    for requirement in profile.get("requirements", []):
        candidates = candidate_fluids if requirement.get("unit") == "mB" else candidate_items
        if candidates:
            item = rng.choice(candidates)
            rows.append(
                {
                    "query": requirement["query"],
                    "required": requirement["required"],
                    "unit": requirement["unit"],
                    "observed_name": item.get("display_name", requirement["query"]),
                    "available": item.get("amount", 0),
                    "craftable": bool(item.get("is_craftable", False)),
                }
            )
        else:
            rows.append(
                {
                    "query": requirement["query"],
                    "required": requirement["required"],
                    "unit": requirement["unit"],
                    "observed_name": None,
                    "available": None,
                    "craftable": None,
                }
            )
    return rows


def make_observation(
    category: str,
    seed: str | None,
    ae: dict[str, Any],
    rng: random.Random,
    knowledge_sources: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any], str]:
    profile = CATEGORY_PROFILES[category]
    ae_online = bool(ae.get("available", True)) and rng.random() > 0.08
    chat_online = rng.random() > 0.06
    image_present = rng.random() < 0.55
    image_online = image_present and rng.random() > 0.1
    chat_confidence = rng.choice([0.62, 0.71, 0.79, 0.86, 0.93])
    server_issue = rng.random() > 0.2
    image_label = rng.choice(["minecraft_other", "not_minecraft", "uncertain"])
    private_dimension = rng.random() < 0.2
    inventory = _sample_inventory(profile, ae, rng) if ae_online else []
    missing_services = []
    if not ae_online:
        missing_services.append("ae_inventory")
    if not chat_online:
        missing_services.append("chat_recognition")
    if image_present and not image_online:
        missing_services.append("image_recognition")

    summary = dict(ae.get("summary", {})) if ae_online else {}
    observation = {
        "schema": "base_observation.v2",
        "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user_goal": rng.choice(QUERY_VARIANTS["degraded" if missing_services else category]),
        "services": {
            "ae_inventory": {
                "called": True,
                "available": ae_online,
                "refreshed": True,
            },
            "chat_recognition": {
                "called": True,
                "available": chat_online,
                "label": "gtnh_server_issue" if server_issue else "daily_chat",
                "server_issue_probability": chat_confidence if server_issue else round(1 - chat_confidence, 2),
            },
            "image_recognition": {
                "called": image_present,
                "available": image_online,
                "label": image_label if image_online else "not_provided" if not image_present else "unavailable",
                "private_dimension": private_dimension if image_online else None,
            },
            "gtnh_detail": {
                "called": False,
                "mode": "static_versioned_knowledge",
            },
        },
        "ae": {
            "summary": summary,
            "inventory_checks": inventory,
        },
        "chat": {
            "recent_signals": [seed] if seed else [],
        },
        "server_status": {
            "source": "chat_recognition",
            "available": chat_online,
            "likely_server_issue": server_issue if chat_online else None,
            "server_issue_probability": (
                chat_confidence if server_issue and chat_online
                else round(1 - chat_confidence, 2) if chat_online
                else None
            ),
            "summary": (
                "本轮聊天信号倾向服务器故障或运维问题。"
                if chat_online and server_issue
                else "本轮聊天未显示明确服务器故障。"
                if chat_online
                else "聊天识别不可用，服务器状况未知。"
            ),
        },
        "image": {
            "summary": (
                "识别到 GTNH/Minecraft 画面；未细分到机器或底座布局。"
                if image_online and image_label == "minecraft_other"
                else "识别到私人维度黑白格地板特征。"
                if image_online and private_dimension
                else "截图不属于明确 Minecraft/GTNH 画面。"
                if image_online
                else "本轮没有可用图片结论。"
            )
        },
        "machine_status": {
            "source": "image_recognition",
            "available": image_online,
            "screenshot_label": image_label if image_online else None,
            "private_dimension": private_dimension if image_online else None,
            "summary": (
                "识别到 GTNH 画面，但未细分具体机器状态。"
                if image_online
                else "没有可用机器截图结论。"
            ),
        },
        "static_constraints": {
            "gtnh_version": "2.9.x",
            "knowledge_sources": knowledge_sources or [],
            "rules": [
                "库存数字必须来自本轮 AE 快照。",
                "图片分类只表示类别，不能据此编造机器细节。",
                "GTNH 机制只用于约束检查顺序，不重复调用详解服务。",
            ],
        },
        "missing_services": missing_services,
    }
    return observation, category


def make_answer(observation: dict[str, Any], category: str, rng: random.Random) -> dict[str, Any]:
    profile = CATEGORY_PROFILES[category]
    missing = list(observation["missing_services"])
    ae_checks = observation["ae"]["inventory_checks"]
    gaps = []
    for row in ae_checks:
        if row["available"] is None:
            continue
        if int(row["available"]) < int(row["required"]):
            gaps.append(
                {
                    "item": row["query"],
                    "available": row["available"],
                    "required": row["required"],
                    "unit": row["unit"],
                    "shortfall": int(row["required"]) - int(row["available"]),
                    "craftable": row["craftable"],
                }
            )

    if "ae_inventory" in missing:
        diagnosis = "AE 库存服务本轮不可用，无法确认真实缺口；以下只能按聊天与图片信号做保守排序。"
        action = "先恢复 AE 快照，再确认目标产物的两级前置；恢复前只做安全的单机检查。"
        confidence = 0.38
    elif observation["services"]["chat_recognition"]["available"] is False:
        diagnosis = "AE 库存可用，但聊天识别本轮不可用；优先按库存缺口和静态检查规则判断。"
        action = f"先处理 AE 中已确认的材料缺口，再{'、'.join(profile['checks'][:2])}。"
        confidence = 0.62
    else:
        diagnosis = profile["bottleneck"]
        action = profile["action"]
        confidence = 0.84 if ae_checks else 0.72

    if gaps:
        confirmed = gaps[0]
        action = (
            f"先补 {confirmed['item']}，当前缺口 {confirmed['shortfall']} "
            f"{confirmed['unit']}；随后{profile['action']}"
        )
    elif not ae_checks and "ae_inventory" not in missing:
        action += " 当前没有指定物品需求，先选定一个最终产物以形成可核验缺口。"

    evidence = [
        f"AE refreshed={observation['services']['ae_inventory']['refreshed']}",
        f"chat label={observation['services']['chat_recognition'].get('label')}",
        f"image label={observation['services']['image_recognition'].get('label')}",
        "gtnh_detail_called=false",
    ]
    if gaps:
        evidence.append(f"confirmed_shortfall={gaps[0]['item']}:{gaps[0]['shortfall']}")
    if observation["chat"]["recent_signals"]:
        evidence.append(f"chat_signal={observation['chat']['recent_signals'][0][:60]}")

    fallback = (
        "AE 恢复后重新执行本诊断。"
        if "ae_inventory" in missing
        else "若单配方灰度运行仍失败，停止扩产，改为补充机器状态截图与维护仓读数。"
    )
    return {
        "diagnosis": {
            "stage_hint": profile["stage"] if category != "general" else "unknown",
            "summary": diagnosis,
            "confidence": round(confidence + rng.uniform(-0.03, 0.03), 2),
        },
        "top_bottleneck": {
            "category": category,
            "evidence": evidence[:4],
            "missing_services": missing,
        },
        "priority_action": {
            "action": action,
            "why": f"当前证据更支持先处理 {category} 链路，而不是同时扩建多条产线。",
            "material_gaps": gaps[:3],
            "fallback": fallback,
        },
        "next_checks": profile["checks"][:3],
        "do_not_do": profile["avoid"][:2],
    }


def build_record(
    observation: dict[str, Any],
    answer: dict[str, Any],
    *,
    source_ids: list[str],
) -> dict[str, Any]:
    user_content = (
        "请根据本轮强制刷新后的观测，给出基地下一步。"
        "\nBASE_OBSERVATION\n"
        + json.dumps(observation, ensure_ascii=False, separators=(",", ":"))
    )
    return {
        "id": hashlib.sha256(user_content.encode("utf-8")).hexdigest()[:20],
        "sources": source_ids,
        "kind": "subjective_base_diagnosis",
        "question_type": "subjective",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chat-dataset", type=Path, default=DEFAULT_CHAT_DATASET)
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--validation", type=int, default=100)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)
    ae = capture_ae_snapshot(args.outdir)
    seeds = load_chat_seeds(args.chat_dataset)
    documents = load_static_documents(STATIC_DOCUMENTS)
    quick_facts = load_quick_facts()
    categories = list(CATEGORY_PROFILES)

    splits = {"train": args.train, "validation": args.validation, "test": args.test}
    knowledge_counts = {"train": 100, "validation": 15, "test": 15}
    objective_counts = {"train": 90, "validation": 15, "test": 15}
    for split, count in splits.items():
        rows: list[dict[str, Any]] = []
        for index in range(count):
            category = categories[index % len(categories)]
            candidates = seeds.get(category, [])
            seed = rng.choice(candidates) if candidates else None
            observation, actual_category = make_observation(
                category,
                seed,
                ae,
                rng,
                knowledge_meta(documents),
            )
            answer = make_answer(observation, actual_category, rng)
            source_ids = [f"ae_snapshot_capture.json", f"chat_dataset:{category}"]
            rows.append(build_record(observation, answer, source_ids=source_ids))
        cards = [
            (document, section)
            for document in documents
            for section in document["sections"]
            if section["heading"] != "资料依据"
        ]
        for index in range(knowledge_counts[split]):
            document, section = cards[index % len(cards)]
            rows.append(make_knowledge_record(document, section))
        fact_questions = [
            (fact, question)
            for fact in quick_facts
            for question in objective_questions(fact)
        ]
        for index in range(objective_counts[split]):
            fact, question = fact_questions[index % len(fact_questions)]
            rows.append(make_objective_fact_record(fact, question))
        rng.shuffle(rows)
        write_jsonl(args.outdir / f"{split}.jsonl", rows)

    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "chat_dataset": str(args.chat_dataset),
        "ae_available_at_build": ae.get("available", False),
        "ae_captured_at": ae.get("captured_at"),
        "core_splits": splits,
        "knowledge_examples": knowledge_counts,
        "objective_examples": objective_counts,
        "total_splits": {
            split: splits[split] + knowledge_counts[split] + objective_counts[split]
            for split in splits
        },
        "chat_seed_counts": {key: len(value) for key, value in seeds.items()},
        "categories": list(CATEGORY_PROFILES),
        "static_documents": [
            {
                "path": document["path"],
                "sha256": document["sha256"],
                "sections": len(document["sections"]),
            }
            for document in documents
        ],
        "system_prompts": {
            "subjective": SYSTEM_PROMPT,
            "objective": OBJECTIVE_SYSTEM_PROMPT,
        },
        "service_contract": {
            "preflight": ["subjective_or_objective"],
            "subjective": [
                "ae_inventory_refresh",
                "chat_recognition",
                "image_recognition_if_present",
                "server_status",
                "machine_status",
            ],
            "objective": [
                "local_markdown_or_quick_facts",
                "online_gtnh_wiki_if_missing",
                "append_wiki_result_to_knowledge/wiki_learned.md",
            ],
            "not_called": ["gtnh_detail"],
        },
    }
    (args.outdir / "dataset_manifest.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

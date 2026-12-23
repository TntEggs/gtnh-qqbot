"""Deterministic preflight routing for AE inventory and knowledge answers."""

from __future__ import annotations

import re
from typing import Any

_INVENTORY_PATTERNS = (
    re.compile(r"(?:AE|ME)\s*(?:里|内|中|仓库|库存)", re.I),
    re.compile(r"(?:我的|我方|基地里|家里|当前|现在).{0,8}(?:库存|存量|材料|物品|够不够|缺)"),
    re.compile(r"(?:基地|产线).{0,6}(?:缺|不够|不足|短缺)"),
    re.compile(r"(?:有没有|还有多少|剩多少|有多少|够不够|够用吗|缺多少|缺什么)"),
    re.compile(r"(?:补产|补货|库存缺口|材料缺口|原料缺口|AE快照|扫描AE|查库存)"),
    re.compile(r"(?:基地|产线).{0,8}(?:下一步|接下来|现状|情况|卡住|卡关|诊断|瓶颈)"),
    re.compile(r"(?:下一步|接下来|现在该做|优先做什么|先做什么|怎么解决).{0,8}(?:基地|产线)?"),
)

_KNOWLEDGE_PATTERNS = (
    re.compile(r"(?:并行|超频|批处理).{0,6}(?:多少|上限|最大|上限是多少)"),
    re.compile(r"(?:最大并行|并行上限|最大批次|批处理上限)"),
    re.compile(r"(?:EU/t|耗电|功率|电压|效率|温度|产能).{0,8}(?:多少|怎么算|上限|是多少)"),
    re.compile(r"(?:怎么做|如何做|怎么合成|配方是什么|需要什么材料|有什么用|怎么用|怎么接|机制|原理)"),
    re.compile(r"(?:什么方块|哪些方块|什么电压|电压要求|要多少电压)"),
    re.compile(r"(?:怎么来|从哪来|来源是什么|怎么获得|如何获得|怎么生产)"),
    re.compile(r"(?:推荐|选择).{0,8}(?:发电|燃料|能源|产线)"),
    re.compile(r"(?:放热壁炉|吸热冰箱|工业高炉|聚变反应堆|装配线|大型化学反应釜)"),
)

_GTNH_CONTEXT = re.compile(
    r"(?:GTNH|格雷|GregTech|AE2|ME网络|工业高炉|聚变|装配线|放热壁炉|"
    r"吸热冰箱|碳纳米蜂群|碳纳米|纳米锻炉|灵宝|灵宝锭|Ichorium|"
    r"钛|铌|钨|铱|铟|铂|"
    r"量子计算机|鸿蒙之眼|星门|服务器崩|"
    r"整合包|任务书|NEI|EU/t)",
    re.I,
)

_CASUAL_PATTERNS = re.compile(
    r"(?:你好|您好|谢谢|晚安|早上好|晚上好|你是谁|讲个笑话|聊聊天|"
    r"心情|天气|吃什么|好玩吗|怎么样|你觉得|喜欢什么|在吗)"
)


def route_question(text: str) -> dict[str, Any]:
    """Return a deterministic answer route before any live service is called."""
    normalized = " ".join(str(text or "").split())
    inventory_matches = [
        pattern.pattern for pattern in _INVENTORY_PATTERNS if pattern.search(normalized)
    ]
    knowledge_matches = [
        pattern.pattern for pattern in _KNOWLEDGE_PATTERNS if pattern.search(normalized)
    ]

    # Explicit personal stock / gap language always wins. A question can mention
    # machine mechanics and still need the player's inventory after routing.
    if inventory_matches:
        return {
            "scan_ae": True,
            "question_type": "subjective",
            "route": "live_ae",
            "reason": "问题包含个人库存、缺口或基地当前状态，需要刷新 AE。",
            "matched": inventory_matches,
        }
    if knowledge_matches:
        return {
            "scan_ae": False,
            "question_type": "objective",
            "route": "knowledge",
            "reason": "问题询问通用机制、配方或机器参数，不需要个人库存。",
            "matched": knowledge_matches,
        }
    if _CASUAL_PATTERNS.search(normalized) or not _GTNH_CONTEXT.search(normalized):
        return {
            "scan_ae": False,
            "question_type": "casual",
            "route": "casual_chat",
            "reason": "未涉及 GTNH 知识或个人基地状态。",
            "matched": [],
        }
    return {
        "scan_ae": False,
        "question_type": "casual",
        "route": "casual_chat",
        "reason": "没有检测到明确机制问题，按普通对话处理。",
        "matched": [],
    }

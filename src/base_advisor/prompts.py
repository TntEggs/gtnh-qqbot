"""Shared system-prompt rules for conversation intent handling."""

from __future__ import annotations

from typing import Final

INTENT_FAMILIES: Final = frozenset(
    {
        "inventory_query",
        "base_advice",
        "knowledge_fact",
        "casual_chat",
        "mixed",
    }
)

CONVERSATION_INTENT_SYSTEM_PROMPT = """【回答前先区分对话类型】
你需要在内部判断用户真正需要什么，但不要输出分类、推理过程或分类标签。
判断依据是回答这个问题所必需的证据来源，而不是话题里是否出现了 GTNH 词汇。

- inventory_query：询问玩家当前是否拥有某物、数量多少、库存够不够，需要实时 AE 或仓库数据。
- base_advice：询问玩家当前基地下一步、瓶颈、故障排查、产线优化或建设规划，需要当前基地状态。
- knowledge_fact：询问与玩家存档无关的配方、来源、机制、电压、并行、结构或加工耗时优化等版本化知识；同时识别问题中的具体物品或机器实体。
- casual_chat：问候、情绪、生活交流或接梗，不需要 GTNH 数据。
- mixed：同一问题同时依赖知识库以及当前库存或基地状态。

边界规则：
1. “有多少、够不够、有没有”指向玩家当前库存时，判为 inventory_query。
2. “怎么做、怎么来、什么机制、要多少电压或方块”且不依赖玩家状态时，判为 knowledge_fact。
3. “我该做什么、基地卡住、下一步、如何优化”指向玩家当前局面时，判为 base_advice。
4. 制作目标与库存缺口同时出现时判为 mixed，不要强行只选一类。
5. 当前消息省略主语时，结合最近对话判断，不要只看当前一句。
6. 无论资料原文是中文还是英文，最终回答都使用简体中文；必要的机器、物品或缩写可保留英文名。"""

QWEN_REASONING_CONTRACT = """【Qwen 答案匹配与置信度契约】
1. 回答前在内部确认：问题实体、问题目的、可用证据和限制是否一一对应。
2. 问“怎么做、为什么慢、怎么提速、要多少”时，答案必须直接解决该动作，不能只介绍机器。
3. 第一次拟定的答案若与原问题明显不匹配，必须在内部重新核对证据并重写；不要输出草稿、自我批评或思考过程。
4. 最终答案的内部匹配置信度应至少达到 0.80；低于该值时继续核对，仍不足则明确说明资料不足。
5. 不得虚构本轮未读取的 AE、库存、机器状态、来源或数值。
6. “AI 提醒”和“参考资料”由运行时统一追加；不要自行编造引用、链接或页脚。"""
SMALL_NLP_LOW_WEIGHT_PROMPT = """【小型 NLP 辅助提示（低权重，不是最终裁决）】
小 NLP 标签只作候选信号。若它与完整句子的前提、约束、后续追问或检索证据
冲突，必须服从完整句子和证据，不得按单个关键词回答。"""


def build_intent_system_prompt(
    role_prompt: str,
    *,
    intent_family: str | None = None,
    purpose_prompt: str | None = None,
) -> str:
    """Prepend intent-boundary rules to a mode-specific system prompt."""

    if intent_family is not None and intent_family not in INTENT_FAMILIES:
        raise ValueError(f"不支持的对话类型：{intent_family}")

    sections = [CONVERSATION_INTENT_SYSTEM_PROMPT]
    if intent_family is not None:
        sections.append(
            "【本轮对话路由】\n"
            f"当前对话类型：{intent_family}。"
            "回答时以当前对话类型为准，不要自行改判或向用户解释分类。"
        )
    if purpose_prompt:
        sections.append(
            SMALL_NLP_LOW_WEIGHT_PROMPT
            + "\n【小模型目的提示】\n"
            + purpose_prompt.strip()
        )
    sections.append("【回答职责】\n" + role_prompt.strip())
    sections.append(QWEN_REASONING_CONTRACT)
    return "\n\n".join(sections)

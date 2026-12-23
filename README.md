# GTNH QQBot — GTNH Quest Diagnosis Assistant

[![Vibe Coding](https://img.shields.io/badge/Development-Vibe%20Coding-ff69b4)](#vibe-coding-声明)
[![Model Card](https://img.shields.io/badge/Model-Card%20%2F%20Limits-blue)](MODEL_CARD.md)
[![License](https://img.shields.io/badge/License-Code%20MIT%20%2B%20Data%20Layers-yellow)](DATA-LICENSE.md)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)](MODEL_CARD.md)

**创作者 / Creators**：TntEggs（人类维护者）；DeepSeek（Vibe Coding AI 模型后端与大模型协作创作者）；OpenAI Codex（AI 编码代理）。完整署名和职责边界见 [AUTHORS.md](AUTHORS.md)。

> **重要说明：这是 Vibe Coding 项目。** 代码、测试和文档大量由 AI 编码代理在
> 人类审查下生成；可能存在遗漏、错误或第三方许可风险。请先阅读
> [MODEL_CARD.md](MODEL_CARD.md) 中的能力上限、能力下限和已知具体问题。
>
> 原始 bundle 的 182 个可审计文本文件均已恢复校验，另附本模型卡；本仓库**不包含** Qwen 底座权重、v12
> LoRA 权重、大型知识快照、真实 QQ/玩家数据或 API Key。代码为 MIT；Wiki、
> 数据、底座和适配器是分层许可，不能把整个仓库当成单一 MIT 商业模型。
>
> v12 LoRA 适配器（`adapter_model.safetensors`、`adapter_config.json`）通过
> [v0.1.0 Release](https://github.com/TntEggs/gtnh-qqbot/releases/tag/v0.1.0)
> 单独发布，不进入 Git 历史；其许可为非商业研究、学习和个人使用，底座
> `Qwen/Qwen2.5-1.5B-Instruct` 仍需从上游另行下载。
> Hugging Face 模型仓库：https://huggingface.co/TntEggs/gtnh-qqbot-unified-1.5b-v1

================================================================================
GTNH Quest Diagnosis Bot
================================================================================

当前 v12 已切换为单模型架构：`Qwen2.5-1.5B-Instruct + adapters/gtnh`。
QuestionNLP、语义路由头、群聊领域分类器、AE 访问头、Qwen3-0.6B 和旧多 LoRA
不进入当前模拟器或发布包。启动入口为 `start_qqbot_sim_v12.bat`，架构与训练
细节见 `docs/advisor-architecture.md` 和 `models/README.md`。

另有尚未替换默认入口的 7B 实验链路：它合并全部中英文 Wiki 快照、任务书、
计算器、本地 Markdown、QQ 高置信问答和测试题库，并提供 8GB RTX 4060
QLoRA 与 12GB RTX 3060 4-bit 推理配置。流程见
`docs/full-dataset-and-7b-qlora.md`；在验证效果前不要把 v12 的 1.5B 基线
直接切换为 7B。

面向 GTNH 玩家群的 QQ 卡关诊断 Agent：读取玩家任务进度，结合 GTNH Wiki
结构化数据，输出"优先动作 + 理由 + 条件分支"，而不是只做 Wiki 查询机器人。

开发方式：Vibe Coding（Codex CLI 作为编码 Agent，DeepSeek 作为模型后端）
运行载体：QQ 群 Bot（OneBot 协议）
核心能力：玩家状态 + Wiki 事实 -> 条件化建议
非目标：通用游戏百科问答、全自动代打、修改游戏客户端

仓库标签：vibe-coding / codex / deepseek / qq-bot / nonebot2 / gtnh / agent
许可证：原创代码 MIT；Wiki 数据、底座模型和训练适配器采用分层许可，
详见 `NOTICE` 与 `DATA-LICENSE.md`
致谢：见 `ACKNOWLEDGEMENTS.md`


================================================================================
VIBE CODING 声明
================================================================================

本项目是一个 vibe coding 项目：绝大部分代码由 AI 编码 Agent（Codex CLI +
DeepSeek）在人类的方向判断、架构决策和 PR 审查下生成。

开源发布时必须保留 Vibe Coding 来源说明。AI 生成与人工审查不会改变 Wiki、
游戏模组、群聊数据或底座模型的第三方许可。

人类负责：选题、收窄场景、定义工具边界、设计输出契约、写验收标准、审查每
一处 PR、判断哪些建议可上线。

Agent 负责：按 README 与 AGENTS.md 的约束实现模块、补测试、改文档。

不声称：代码全部手写、架构完全原创、建议 100% 最优。

声称：每一行提交的代码都经过人类 review，能对着代码讲清楚"为什么这样做、
当时还考虑了什么、哪里做错了"。

如果你也在用 vibe coding 做简历项目，欢迎参考本仓库的 AGENTS.md 与验收标
准，把 Agent 的产出限制在可审查、可回滚的范围内。


================================================================================
0. 给 AI CODING AGENT 的硬性规则
================================================================================

任何 AI Agent 在本仓库工作前，必须遵守：

1. 先读 README.md 和 AGENTS.md，再改代码。
2. 一次只解决一个 Issue；不要顺手重构无关模块。
3. 测试先行：改实现前先写/更新测试，至少覆盖 EvidenceValidator 和状态写入。
4. 禁止编造 Wiki 数值：建议中的具体数值必须带 evidence_id，且必须命中本次
   检索结果。
5. 状态不可信时必须带条件分支：玩家手动录入的状态视为不可信；缺失或冲突时
   输出 conditional_branches。
6. v12 单模型可以直接生成中文回答，但必须经过完整问题、Wiki 证据、用户指令
   和置信度复核；工具调用、实时状态和不可信输入仍使用结构化契约。
7. 不引入重型依赖：优先标准库与已有依赖；新增依赖需在 PR 说明理由。
8. 本地默认 BOT_ADAPTER=mock，不连接真实 QQ；不使用主号。
9. 不提交真实玩家数据、QuestProgress 原始存档、API Key。
10. 提交信息格式：feat: / fix: / test: / docs: / chore:

AGENTS.md 是上述规则的短版本，Codex 会优先读取它。两份文件冲突时，以
AGENTS.md 为准，并提 PR 修正 README。

本项目参考和使用了 GTNH 社区、GTNH 中英文 Wiki、Qwen 团队、开源依赖以及
Vibe Coding 工具的工作。完整致谢与非背书声明见 `ACKNOWLEDGEMENTS.md`。


================================================================================
1. 本项目如何被开发：CODEX + DEEPSEEK
================================================================================

本仓库默认使用 Codex CLI 作为编码 Agent，模型后端为 DeepSeek。

1.1 Codex 配置

仓库根目录提供 .codex/config.toml，锁定本项目的 provider 与模型：

    model = "deepseek-flash"
    model_provider = "deepseek"

    [model_providers.deepseek]
    name = "DeepSeek"
    base_url = "https://api.deepseek.com"
    env_key = "DEEPSEEK_API_KEY"
    wire_api = "responses"

要点：

- base_url 只写到 https://api.deepseek.com，不要加 /v1 或完整端点路径。
- wire_api 必须是 "responses"。旧教程里的 "chat" 在当前 Codex 已失效。
- API Key 只放在环境变量 DEEPSEEK_API_KEY，不写入任何被提交的文件。
- 模型元数据放在 ~/.codex/models.json，由 DeepSeek 官方一键脚本生成，或参照
  官方文档手动补齐。缺少该文件时 Codex 会回退到 fallback 元数据，工具调用可
  靠性下降。

1.2 模型选型

日常改 bug、写插件、补测试、改文档：deepseek-flash（默认模型，成本低，上下文
与输出长度足够）。

跨文件大规模重构、复杂架构设计：deepseek-v4-pro（仅在必要时手动切换）。

本项目绝大多数任务不需要切到 Pro。Codex 启动后用 /model 确认当前模型。

1.3 首次配置检查

    codex --version
    export DEEPSEEK_API_KEY="sk-..."
    codex

进入后执行 /model，确认显示 deepseek-flash。再发一条小任务验证工具调用链路，
例如：

    读取 src/validators/evidence.py，说明它当前校验了哪些字段。

1.4 常见故障排查

401 鉴权失败：DEEPSEEK_API_KEY 未设置或无效。确认变量在运行 codex 的同一
shell 中已导出。

404 / not found：base_url 写错，或误用 wire_api = "chat"。改为
https://api.deepseek.com + wire_api = "responses"。

Model metadata not found：缺少 ~/.codex/models.json。运行官方一键脚本生成，
或手动补模型目录。

切换模型不生效：当前进程未刷新。新开一个 Codex 进程。


================================================================================
2. 项目定位
================================================================================

GTNH 有 3,800+ 任务节点。任务书会引导玩家，但不总是给出当前最优动作，部分
内容可能过时。玩家真正需要的是：

    "以我现在的进度和资源，下一步该做什么？为什么？如果条件不满足，替代路径
    是什么？"

本项目把问题收窄为卡关诊断 + 下一步推荐。

目标：

- 输入：QQ 群消息 + 玩家 GTNH 进度 + 可选背包状态
- 输出：一个优先动作、理由列表、每条理由的 Wiki 证据、条件分支
- 工程重点：工具边界、状态校验、证据校验、QQ 消息分段、幂等与去重

非目标：

- 不做通用聊天陪伴 Bot
- 不做全量 Wiki RAG 问答
- 不修改 GTNH 客户端
- 不承诺建议 100% 最优，只保证可溯源、可解释、可回退


================================================================================
3. 系统架构
================================================================================

QQ 群
  |
  | OneBot 协议
  v
NapCat（协议端，小号）
  |
  v
NoneBot2 / ncatbot5（应用端）
  |
  v
Orchestrator（诊断工作流）
  |- PlayerStateTool     读取/校验玩家进度
  |- WikiRetrieverTool   精确检索 Wiki/配方数据
  |- AdvisorTool         生成结构化建议
  |- EvidenceValidator   校验 evidence 是否命中检索结果
  |- GroupChatFilter     Fast Path 规则链 + Slow Path 调度
  |- SignalExtractor     LLM 结构化提取，输出 CandidateSignal
  |- BaseEvaluator       规则引擎，映射信号->阶段缺口/瓶颈
  |
  v
SQLite（按群/玩家隔离状态）

工具拆分原则

不要做一个"全能 Agent"。用工具边界逼出工程判断：

1. WikiRetrieverTool：只回答"规则/数据是什么"
2. PlayerStateTool：只回答"玩家现在有什么"
3. AdvisorTool：只回答"所以该怎么做"
4. EvidenceValidator：只做证据校验，不生成建议
5. GroupChatFilter / SignalExtractor / BaseEvaluator：只处理群聊感知与基地评
   估，不直接改玩家状态


================================================================================
4. 数据源
================================================================================

4.1 GTNH Wiki

- 中文灰机 Wiki 的 Project:Database 以 JSON 存放结构化数据，位于
  Data:Versions/{版本号}/。
- 配套 模块:DatabaseInterfaces 提供 getIngredients、searchRecipe 等接口。
- 爬取前必须复核站点 robots：英文 Wiki 当前只明确允许
  `/w/api.php?action=mobileview`，中文灰机 Wiki 禁止带 `action=` 的抓取；
  不得用 `action=query` 全站爬取，也不得绕过 Cloudflare 验证。
- 当前 MediaWiki 1.46 已移除 `mobileview` action，实际更新页面时改用
  `/wiki/<页面名>` 的公开渲染页；分类页可用于发现漏页，无需访问受限接口。
- 当前快照来自已验证的浏览器会话；可更新 `knowledge/` 下的结构化实体、
  别名和多方块方块清单，来源、许可、哈希和解析范围见
  `knowledge/gtnh_wiki_catalog_manifest.json` 与
  `docs/wiki-data-snapshot.md`。
- 不要用纯向量相似度回答建议类问题；先精确取页面，再在页面内局部生成。

4.1.1 本地化方块索引

- GTNH 2.9.0b2 本地化文件与 Wiki 结构表合并后，可提取 7,626 个方块、
  机械方块、仓和总线名称，以及 14,278 条名称别名。
- 这些名称可补充 Wiki 页面未收录、或只有图标而没有名称的方块；索引保存在
  `knowledge/gtnh_block_dictionary.jsonl` 和
  `knowledge/gtnh_block_aliases.jsonl`。
- 运行时通过 `WikiCatalog` 按需加载结构化多方块和别名索引；结构问题优先返回
  逐部件数量、范围和来源页，缺失的结构化字段才回退原始 Wiki 快照。

4.2 玩家进度

- 路径：saves/<世界名>/betterquesting/QuestProgress/*.json
- 解析为玩家状态图：已完成任务、当前任务、前置完成度、卡点任务。
- 没有 MCP 时，允许 QQ 指令手动上报：#进度 MV、#卡在 高压机器。

4.3 可选增强：GTNH MCP

- 通过 Hermes Link 模组读取游戏内聊天、位置、血量、背包。
- 属于可选增强；MVP 不依赖 MCP，不提交模组文件，只写适配层和 mock。

4.4 实时 AE 库存

- 实时源：`https://frp-ice.com:29860`
- 只读接口：`GET /api/guest/state`
- 当前返回物品、液体、可合成样板和 CPU 状态；访客模式不需要 Token。
- Bot 建议通过本地适配接口读取，不直接依赖 OC-AE Agent 的原始大 JSON，
  也不向 AE 提交合成订单。
- 当前源证书与公网域名不匹配，本地适配器默认关闭 TLS 校验以保证可连接；
  源站换成受信任证书后应设置 `AE_VERIFY_TLS=true`。

启动本地只读接口：

    python -m scripts.ae_inventory_api

默认监听 `http://127.0.0.1:8765`。接口：

    GET /health
    GET /v1/ae/snapshot
    GET /v1/ae/items?q=青金石粉&limit=20
    GET /v1/ae/fluids?q=氖&limit=20
    GET /v1/ae/advice?q=青金石粉&required=256
    POST /v1/ae/advice

查询单项库存并生成补货建议：

    curl "http://127.0.0.1:8765/v1/ae/advice?q=青金石粉&required=256"

一次检查多个需求：

    curl -X POST "http://127.0.0.1:8765/v1/ae/advice" \
      -H "Content-Type: application/json" \
      -d '{
        "requirements": [
          {"query": "青金石粉", "required": 256, "unit": "item"},
          {"query": "氖", "required": 100000, "unit": "mB"}
        ],
        "refresh": true
      }'

建议接口的判定是确定性的：

- 库存足够：返回 `sufficient`，不建议补产。
- 有缺口且 AE 有可合成样板：返回 `insufficient`，给出缺口和 CPU 容量。
- 有缺口但未标记可合成：返回 `insufficient`，提示检查原料或手动补充。
- 模糊搜索命中多个物品：返回 `ambiguous` 和候选列表，不猜测库存。
- 完全未命中：返回 `missing`，不编造物品或配方。

最终 Bot 也可以直接在当前进程内调用，无需经过 HTTP：

    from src.api.inventory_api import InventoryService
    from src.integrations.ae_inventory import AEInventoryClient

    service = InventoryService(AEInventoryClient())
    result = service.advise(
        [{"query": "青金石粉", "required": 256, "unit": "item"}]
    )
    print(result["advice"][0]["action"])

原始响应会短暂缓存 5 秒，避免 Bot 每次回答都重复下载数 MB 的库存。
需要强制获取最新状态时，查询参数使用 `refresh=true`。


================================================================================
5. 建议输出契约
================================================================================

AdvisorTool 必须输出如下 JSON，再由渲染层转成 QQ 消息：

    {
      "priority_action": "先补做任务 A 的前置任务 B",
      "reasons": [
        {
          "text": "任务 B 是任务 A 的硬前置",
          "evidence_id": "quest:B"
        },
        {
          "text": "当前电压阶段缺少某机器，任务 B 奖励该机器",
          "evidence_id": "recipe:machine_x"
        }
      ],
      "conditional_branches": [
        {
          "condition": "如果背包中已有机器 X",
          "action": "跳过任务 B，直接做任务 C"
        }
      ],
      "confidence": "medium",
      "missing_state": ["backpack"]
    }

EvidenceValidator 规则

- evidence_id 必须命中本次检索结果集合。
- 未命中的理由：删除，或降级为"推测"，不得输出具体数值。
- missing_state 非空时，必须至少有一个 conditional_branches。
- 校验失败时：回退重新检索一次；仍失败则返回"信息不足 + 需要玩家补充的状态"。


================================================================================
6. 群聊学习与基地评估（自动模式）
================================================================================

6.1 两级过滤管道

Fast Path（确定性规则，零 LLM 成本）：

1. 来源准入：只处理白名单 GTNH 群；忽略 Bot 自身消息和 # 指令。
2. 长度与形态：剔除纯表情、纯图片、过短消息、无新增文本的纯引用。
3. GTNH 锚点词命中：必须命中至少一个锚点词（电压阶段、关键机器、资源、任务
   词）。
4. Meme 粗筛：剔除纯复读、常见梗模板、无实质内容的短句。

Slow Path（LLM 批量判断 + 结构化提取）：

通过 Fast Path 的消息按时间窗口批量交给 LLM，输出限定枚举的 JSON：

    {
      "is_server_related": true,
      "confidence": "high",
      "player_hint": "发言者标识（仅用于候选匹配）",
      "extracted_signals": [
        {"type": "tier", "value": "HV", "quote": "HV电路板快把我掏空了"},
        {"type": "machine", "value": "高炉", "quote": "终于把高炉搭起来了"}
      ]
    }

信号类型限定为：tier、machine、bottleneck、quest。超出枚举的输出直接丢弃，
不猜测。

6.2 候选队列

- 提取结果写入 candidate_signal 表，按 group_id + user_id 隔离。
- 不自动写入 player_state。同一玩家时间窗口内 >= 2 次一致信号，或与当前状
  态冲突时，才触发"待确认"流程。
- 玩家回复 #确认 或 #忽略 后，才写入或丢弃。
- 原始群聊文本不落库；quote 只保留短片段，不含 @ 和 QQ 号。

    CREATE TABLE candidate_signal (
      id INTEGER PRIMARY KEY,
      group_id TEXT NOT NULL,
      user_id TEXT NOT NULL,
      signal_type TEXT NOT NULL,      -- tier / machine / bottleneck / quest
      signal_value TEXT NOT NULL,
      confidence TEXT NOT NULL,       -- high / medium / low
      quote TEXT,                     -- 短引用，仅用于确认展示
      source_message_id TEXT,         -- 仅用于去重
      status TEXT DEFAULT 'pending',  -- pending / confirmed / ignored
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

6.3 基地评估

BaseEvaluator 是规则引擎，不是 LLM。它把信号映射到 GTNH 电压阶段的硬指标：

    {
      "evaluated_tier": "HV",
      "tier_confidence": "medium",
      "evidence": [
        {"type": "tier", "value": "HV", "quote": "HV电路板快把我掏空了"}
      ],
      "gaps": [
        {"item": "AE2", "status": "unconfirmed",
         "note": "当前阶段通常需要 AE2，但未提取到相关信号"}
      ],
      "bottlenecks": ["电路板"],
      "conditional_advice": [
        {
          "condition": "如果 AE2 确实尚未搭建",
          "action": "优先处理 AE2 压印器与存储网络，再推进 HV 电路板批产"
        }
      ],
      "data_sufficiency": "medium",
      "missing_info": ["背包/存储状态", "AE2 是否存在"]
    }

约束：

- 没有 tier 类型证据时，evaluated_tier 返回 "unknown"。
- tier_confidence 或 data_sufficiency 为 low 时，conditional_advice 必须非空。
- 不建议无 Wiki 证据支撑的具体数值；群聊提取的数值只标注为"玩家自述"。


================================================================================
7. QQ 层设计
================================================================================

- 协议端：NapCat，使用专门小号，注意风控。
- 应用端：NoneBot2 或 ncatbot5（后者对 AI 辅助开发更友好）。
- 文档写"基于 OneBot 协议开发"，不写"绕过/破解协议"。
- 长建议分段：第一条摘要气泡，后续引用回复详情。
- 指令幂等：同一消息 ID 不重复处理；发送结果三态（成功/未知/取消），未知状
  态暂停而非重发。
- 群级隔离：按 group_id 和 user_id 隔离状态。

最小指令集

    #诊断             读取状态并给出下一步建议
    #进度 <阶段>      手动上报当前电压阶段
    #卡在 <任务/机器> 手动上报卡点
    #状态             查看当前已记录状态
    #确认 / #忽略     确认或丢弃候选信号
    #帮助             指令说明


================================================================================
8. 目录结构
================================================================================

    .
    |- README.md
    |- AGENTS.md
    |- LICENSE
    |- NOTICE
    |- DATA-LICENSE.md
    |- ACKNOWLEDGEMENTS.md
    |- start_qqbot_sim_v12.bat  当前默认入口
    |- launchers/
    |   |- experimental/         7B 等实验启动器
    |   |- legacy/               历史版本启动器
    |- question_bank/            题库生成器与源数据
    |- docs/
    |   |- knowledge/            GTNH 本地知识文档
    |   |- handoff/              训练交接资料
    |- scripts/                  Python 训练、评测和维护脚本
    |- src/
    |   |- api/
    |   |- base_advisor/
    |   |- chat_style/
    |   |- integrations/
    |   |- perception/
    |   |- tools/
    |- tests/
    |- knowledge/                Wiki 快照与结构化索引
    |- requirements-*.txt
    |- .codex/
    |   |- config.toml
    |- .env.example
    |- .gitignore
    |- data/                     运行时数据，不提交
    |- datasets/                 训练数据，不提交
    |- models/                   模型权重，不提交
    |- dist/                     构建产物，不提交
    |- outputs/                  评测与导出结果，不提交
    |- .cache/                   下载与训练缓存，不提交


================================================================================
9. 环境变量
================================================================================

.env.example：

    BOT_ADAPTER=mock
    NAPCAT_WS_URL=ws://127.0.0.1:3001
    LLM_API_BASE=https://api.deepseek.com
    LLM_API_KEY=
    LLM_MODEL=deepseek-flash
    WIKI_API_BASE=https://gtnh.huijiwiki.com/api.php
    GTNH_VERSION=2.7.0
    SQLITE_PATH=./data/bot.db
    MAX_ADVICE_CHARS=800
    AE_INVENTORY_BASE_URL=https://frp-ice.com:29860
    AE_VERIFY_TLS=false
    AE_CA_BUNDLE=
    AE_CACHE_TTL_SECONDS=5
    AE_HTTP_TIMEOUT_SECONDS=45
    AE_API_HOST=127.0.0.1
    AE_API_PORT=8765

- 本地开发默认 BOT_ADAPTER=mock，不连接真实 QQ。
- LLM_API_KEY 与 Codex 使用的 DEEPSEEK_API_KEY 可以是同一个 Key，但不要提交。
- AE 库存读取只使用访客接口，不保存 Token，也不具备提交合成订单的权限。


================================================================================
10. 开发路线（按 CODEX 可执行任务拆分）
================================================================================

第 1 周：非 Agent 小工具

- 任务 1：实现 WikiRetrieverTool 的最小版本，走 MediaWiki API 标题检索。
- 任务 2：为它写 5 条 fixture 测试，覆盖命中、未命中、空结果。
- 产出：可 CLI 调用的检索脚本 + 测试。

第 2 周：最小 Agent 闭环

- 任务 3：实现 PlayerStateTool，解析脱敏 QuestProgress JSON。
- 任务 4：实现 Orchestrator，跑通 #诊断 -> 读状态 -> 查 1-2 条 Wiki -> 返回
  一条建议。
- 任务 5：实现 EvidenceValidator，未命中的数值不得输出。
- 产出：mock adapter 下完整链路 + 测试。

第 3 周：群聊感知与可量化优化

- 任务 6：实现 GroupChatFilter Fast Path 规则链，纯函数、可单测。
- 任务 7：实现 SignalExtractor 的 schema 校验，超出枚举丢弃。
- 任务 8：实现 candidate_signal 表与 #确认 / #忽略 流程。
- 任务 9：实现 BaseEvaluator 规则引擎，补阶段-机器映射常量与测试。
- 记录优化前后数据：可溯源率、重复回复次数、Fast Path 召回率。

第 4 周：仓库与简历

- README、架构图、失败案例、演示视频。
- 3 条简历 bullet。
- 打 tag v0.1.0。


================================================================================
11. 测试与验收
================================================================================

    pip install -e ".[dev]"
    pytest tests/ -q
    BOT_ADAPTER=mock python -m src.bot.main

MVP 必须满足：

[ ] #诊断 在 mock adapter 下跑通完整链路。
[ ] 建议输出为结构化 JSON，且经过 EvidenceValidator。
[ ] 具体数值无 evidence 时不得输出。
[ ] 状态缺失时至少输出一个条件分支。
[ ] 同一消息 ID 重复投递不会重复回复。
[ ] Fast Path 对 20 条标注样本（10 条服务器相关 / 10 条 meme）召回率 >= 80%，
    且不依赖 LLM。
[ ] CandidateSignal 未经确认不改变 PlayerState。
[ ] 只有 machine 信号、无 tier 信号时，BaseEvaluator 返回 unknown 并附条件
    建议。
[ ] 测试 fixture 全部脱敏/合成，不含真实群聊原文。
[ ] 仓库不包含 API Key、主号信息、原始存档。


================================================================================
12. 简历 BULLET 模板
================================================================================

面向 GTNH（3,800+ 任务节点）设计卡关诊断 Agent，将 BetterQuesting 进度
JSON 解析为玩家状态图，结合 Wiki 结构化配方数据判断任务缺口类型；针对任务
书路线可能过时的问题，引入"前置完成度 + 资源约束"双条件分支，使建议从单一
路径推荐降级为条件化动作集；通过证据字段校验与条件分支降级，使建议中具体数
值可溯源率达到 X%。

设计两级群聊过滤管道：Fast Path 以确定性规则完成零成本粗筛，Slow Path 批量
调用 LLM 做意图判断与信号结构化提取；提取结果进入候选队列并经玩家确认后才
更新状态，避免群聊噪音污染玩家画像。

基于 OneBot 协议封装 QQ 群入口，按群/玩家隔离状态存储；针对长建议超出消息
长度限制，设计"摘要气泡 + 引用回复详情"的分段发送；通过指令幂等与消息去重，
避免重复诊断与重复回复。

使用 Codex CLI + DeepSeek 作为编码 Agent 完成项目开发（vibe coding），通过
项目级 .codex/config.toml、AGENTS.md 与测试先行约束，将 Agent 产出限制在可
审查、可回滚的 PR 范围内。


================================================================================
13. 风险与取舍
================================================================================

NapCat 风控：只用小号；文档写"基于 OneBot 协议"。

MCP 需装模组：MVP 不依赖；手动进度 + mock。

GTNH 小众：README 用通用 Agent 工程词汇描述。

建议过长：结构化输出 + 摘要气泡 + 引用回复。

LLM 编造数值：evidence 校验；未命中不得输出具体数值。

群聊噪音：Fast Path 粗筛 + Slow Path 批量判断 + 候选队列确认。

Agent 改错代码：小步 Issue、测试先行、PR 审查、项目级 Codex 配置锁定模型。

Vibe coding 被质疑：公开声明 + 每行代码可解释 + 保留失败案例与优化前后数据。


================================================================================
14. 许可与数据合规
================================================================================

- 原创代码、脚本和测试：MIT License，见 LICENSE。
- 第三方数据、底座模型和训练适配器不自动适用 MIT，完整范围见
  `NOTICE` 与 `DATA-LICENSE.md`。
- 本项目明确采用 Vibe Coding；代码和文档主要由 AI 编码代理生成，由人类审查
  和验收。该声明不构成对所有生成内容原创性或第三方权利瑕疵的保证。
- Wiki / 游戏数据：遵循 GTNH Wiki 与游戏本身的许可；不得把 Wiki 快照或
  派生数据集重新声明为 MIT。
- 英文 Wiki 当前版权页标注 CC BY-SA 4.0；中文 Wiki 原创内容标注
  CC BY-NC-SA 3.0，英文转译与 MCMOD 来源另有对应许可。结构化索引在
  manifest 中记录来源和许可，不改变原页面许可。
- 玩家数据：不提交真实 QuestProgress 存档、群聊原文、QQ 号；测试 fixture 全
  部为脱敏或合成样本。
- API Key：不提交任何 .env 或 Key；.gitignore 已排除。


================================================================================
15. 如何上传到 GITHUB
================================================================================

以下步骤假设你已安装 git 和 gh（GitHub CLI），并已登录。

    mkdir gtnh-quest-diagnosis-bot && cd gtnh-quest-diagnosis-bot

补齐仓库必备文件：AGENTS.md、LICENSE、NOTICE、DATA-LICENSE.md、
ACKNOWLEDGEMENTS.md、.gitignore、.codex/config.toml、.env.example。

    git init
    git add .
    git commit -m "chore: initial vibe-coded project scaffold"

    gh repo create gtnh-quest-diagnosis-bot --public --source=. --remote=origin --push

    git tag v0.1.0
    git push origin v0.1.0

推送后建议在 GitHub 仓库设置里：

- Description 填：Vibe-coded GTNH quest diagnosis QQ bot. Codex + DeepSeek.
- Topics 填：vibe-coding codex deepseek qq-bot nonebot2 gtnh agent
  game-assistant
- 在 README 顶部确认 Vibe Coding 徽章可见。
- 开启 Issues，并建一个 good-first-issue 标签。


================================================================================
附录：AGENTS.md
================================================================================

    # AGENTS.md

    - 先读 README.md。
    - 一次只解决一个 Issue。
    - 改代码前先写/更新测试。
    - 所有建议输出必须走 EvidenceValidator。
    - 禁止编造 Wiki 数值；无 evidence 的具体数值不得输出。
    - 状态缺失或冲突时，必须输出 conditional_branches。
    - Fast Path 规则链必须纯函数、零网络调用、可单测。
    - Slow Path 的 LLM 输出必须通过 schema 校验，枚举外信号丢弃。
    - CandidateSignal 未经确认不得写入 PlayerState。
    - 本地默认 BOT_ADAPTER=mock，不连接真实 QQ。
    - 不提交真实玩家数据、QuestProgress 原始存档、API Key。
    - 新增依赖需在 PR 说明理由。


================================================================================
一句话总结
================================================================================

GTNH 是背景，本项目写的是"状态 + 检索 -> 条件化建议"的 Agent 工程能力；
Codex + DeepSeek 是这套能力被实现出来的方式；Vibe Coding 是它被公开承认的
开发模式。

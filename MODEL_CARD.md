---
license: other
license_name: layered-mit-and-noncommercial
base_model:
  - Qwen/Qwen2.5-1.5B-Instruct
language:
  - zh
  - en
tags:
  - vibe-coding
  - gtnh
  - qqbot
  - minecraft
  - peft
  - lora
  - text-generation
  - research-prototype
library_name: peft
pipeline_tag: text-generation
---

# GTNH QQBot Unified 1.5B v1 — Model Card

> **Vibe Coding / 研究原型声明**
>
> 本项目是 **Vibe Coding** 项目：主要代码、测试、提示词、训练和数据处理脚本由 AI
> 编码代理（Codex / DeepSeek 等）在人类给出方向、审查和验收的情况下生成。
> 它不是完全人工逐行编写的项目，也不保证每一段 AI 生成内容都正确、完整或没有
> 第三方权利风险。发布本仓库不代表任何模型、Wiki、游戏模组或社区组织为项目背书。

## 1. 模型身份与发布状态

| 项目 | 内容 |
|---|---|
| 当前默认模型 | `Qwen/Qwen2.5-1.5B-Instruct` + 单 LoRA `adapters/gtnh` |
| 模型版本 | v12 单模型基线 |
| 创作者 / Creators | TntEggs（人类维护者）；DeepSeek（Vibe Coding AI 模型后端/协作创作者）；OpenAI Codex（AI 编码代理）。详见 `AUTHORS.md` |
| 底座许可 | Apache License 2.0（由上游仓库分发） |
| 项目适配器许可 | 非商业研究、学习和个人使用；受 `DATA-LICENSE.md` 约束，不等同于 MIT |
| 代码许可 | 原创代码、脚本和测试为 MIT；第三方数据不适用 MIT |
| 训练/知识范围 | GTNH 2.9.0 / 2.9.0b2 时期的中英文 Wiki 快照与结构化索引 |
| 默认运行方式 | 本地模拟器 / mock；不连接真实 QQ，不执行 AE 或游戏写操作 |
| 权重是否在本发布中 | Git 树不含权重；v12 LoRA 约 73.9 MB 通过 [v0.1.0 Release](https://github.com/TntEggs/gtnh-qqbot/releases/tag/v0.1.0) 和 [Hugging Face 模型仓库](https://huggingface.co/TntEggs/gtnh-qqbot-unified-1.5b-v1) 分发；底座约 3.09 GB 不重分发 |
| 大型知识快照是否在本发布中 | **否**：完整 JSONL/CSV 快照见第 4 节缺失清单 |

> 本仓库是可复现的**源码 + 模型卡 + 发布边界**；LoRA 通过 GitHub Release
> 资产单独分发，底座权重和大型知识快照仍不在 Git 中。没有底座模型、大型知识
> 快照和运行依赖时，只能做静态阅读、脚本分析和 mock 测试，不能宣称模型已经
> 可完整推理。

## 2. 能力上限（模型和系统被设计用来做什么）

在完整恢复底座、适配器、知识快照和依赖的环境下，v12 的目标能力是：

1. **中文 GTNH 2.9 知识问答**：围绕机器、配方、电压阶段、多方块结构、供电、
   产线瓶颈、任务推进和基础建设给出中短篇中文回答。
2. **证据约束与条件化建议**：先检索本地中英文 Wiki、结构化实体、别名和多
   方块清单，再生成回答；证据不足、状态缺失或存在冲突时应明确标记未知并给出
   条件分支，而不是伪造具体数值。
3. **确定性工具辅助**：通过本地计算器、别名索引、结构组件索引和输出格式
   校验，减少纯生成模型直接编造数字的风险。
4. **单适配器 v12 路径**：只加载一个 Qwen2.5-1.5B-Instruct 底座和一个
   `adapters/gtnh` LoRA；旧的 QuestionNLP、语义路由头、AE 访问头、0.6B 模型
   和多 LoRA 不进入当前默认入口。
5. **上下文和生成长度**：运行时默认 `max_input_tokens=6144`、
   `max_new_tokens=384`；实际效果仍受底座模型能力、检索质量和输入数据影响。
6. **可选只读状态接入**：历史/兼容模块可以读取本地 mock 或外部只读 AE 快照，
   但 v12 的机制题、Wiki 题和工艺提速题固定不读取 AE；默认不是实时游戏客户端。

## 3. 能力下限、非目标和明确不保证

以下内容属于当前公开版本的硬边界。未满足前提时，系统应当降级、报缺失或要求
用户补充数据，而不是“猜一个答案”：

1. **不能仅凭本仓库独立启动模型**：没有底座权重、LoRA 权重、完整知识快照和
   运行依赖时，不构成可推理模型；文档中的 prompt/schema 不能替代权重。
2. **不保证事实正确或最优**：1.5B 生成模型可能出现遗漏、误解、格式错误和中
   文事实幻觉；检索命中也不等于逻辑推理一定正确。精确配方、温度、数量、概率
   和版本差异仍应以当前 NEI 和对应 Wiki 页面为准。
3. **不保证实时状态**：没有显式提供 AE 库存、QuestProgress、背包或截图数据
   时，不能判断玩家当前库存、任务进度、机器状态或基地供电。旧快照不能当作
   实时状态；AE 接口按设计只读，不能提交合成订单或修改游戏。
4. **不是通用游戏百科或通识模型**：非 GTNH 主题、其他版本、通用聊天、个人
   陪伴、绕过游戏机制、修改客户端或全自动代打均不是目标。
5. **7B/QLoRA 是实验链路**：仓库提供 7B 4-bit QLoRA 脚本和 8GB/12GB 显存
   配置，但默认入口仍是 1.5B v12；未证明 7B 已经优于 v12，也不应直接替换。
6. **不自动连接真实 QQ**：默认使用 mock adapter；连接真实 QQ 需要部署者自行
   配置 OneBot/NapCat 小号、权限、隐私过滤和风控措施，不能使用主号或公开真实
   群聊数据。
7. **不允许商业化再分发第三方数据/适配器**：代码是 MIT，但 Wiki 内容、游戏
   本地化、数据集和本项目适配器采用分层许可，其中含 CC BY-NC-SA 3.0 非商业
   材料；适配器不得被重新声明为 MIT，商用前需自行取得额外授权。

## 4. 已知具体问题（发布时如实记录）

### 4.1 Git 树不包含模型权重，LoRA 通过 Release 单独发布

Bundle 明确说明权重因体积和分布原因留在另一台模型电脑，未嵌入 ZIP；发布整理
时已将用户提供的 v12 LoRA 作为 `v0.1.0` Release 资产上传，不写入 Git 历史：

- 底座：`Qwen/Qwen2.5-1.5B-Instruct` 约 3,087,467,144 bytes，需从上游另行
  下载或合法镜像获取。
- v12 适配器：`adapter_model.safetensors` 约 73,911,112 bytes（Release 资产），
  且为**非商业研究、学习和个人使用**许可；Git 树不包含二进制权重。
- `adapter_config.json`（Release 资产）记录 `Qwen/Qwen2.5-1.5B-Instruct`
  底座与 LoRA 参数；tokenizer 配套文件和训练指标仍未包含。

### 4.2 大型知识快照未嵌入

当前 bundle 只包含 182 个文本文件/清单，不包含完整知识运行时的 10 个大文件，
因此部分 Wiki/别名/多方块测试无法在纯 bundle 环境通过：

- `knowledge/gtnh_block_aliases.jsonl`（约 4.7 MB）
- `knowledge/gtnh_block_dictionary.csv`（约 1.15 MB）
- `knowledge/gtnh_block_dictionary.jsonl`（约 1.88 MB）
- `knowledge/gtnh_localization.jsonl`（约 8.04 MB）
- `knowledge/gtnh_wiki_aliases.csv`（约 2.09 MB）
- `knowledge/gtnh_wiki_aliases.jsonl`（约 3.87 MB）
- `knowledge/gtnh_wiki_entities.jsonl`（约 5.95 MB）
- `knowledge/gtnh_wiki_multiblocks.jsonl`（约 3.55 MB）
- `knowledge/wiki_snapshot.jsonl`（约 15.03 MB）
- `knowledge/wiki_zh_snapshot.jsonl`（约 36.43 MB）

缺失这些文件时，运行时代码可以读取和做部分 mock 测试，但完整知识库检索、精确
多方块数量、别名覆盖和部分路由测试不保证可用。不要把缺失知识快照误判为模型
已经具备同等知识。

### 4.3 当前测试状态（不是“全部通过”）

本次发布整理时进行了 bundle 解包和校验：

- Bundle 嵌入文件：**182 / 182** 个文件恢复并匹配索引 SHA-256。
- 本地环境（Python 3.12，安装了 pytest/torch/transformers/PIL 等）跑完整
  `pytest tests -q`：**211 passed, 17 failed, 1 skipped**。
- 单独跑 v12 相关核心集合（`test_unified_runtime.py`、
  `test_unified_package.py`、`test_unified_wiki_dataset.py`、
  `test_response_format.py`、`test_advisor_architecture.py`、
  `test_conversation_prompts.py`、`test_gtnh_calculator*.py`）：
  **38 passed, 1 failed**。

失败原因主要是：

1. 第 4.2 节的大型知识文件未随 bundle 提供，导致 Wiki/结构/别名相关断言无法
   完成。
2. 验证环境没有安装 `opencv-python-headless`，图片管线测试在 `import cv2`
   处失败。
3. 若干旧 QuestionNLP/小模型兼容测试依赖旧模型产物或旧环境；v12 已明确不
   加载这些旧模型。
4. 新版 `transformers` 会把测试占位路径 `.does-not-load` 误判为 Hugging Face
   repo id，导致 legacy `BaseSituationAdvisor` 测试报 `HFValidationError`；
   这项是环境/版本兼容问题，不代表 v12 unified runtime 通过。

这些测试结果来自 bundle 文件与当前机器环境，不是上游作者发布的最终评测；
本仓库**没有**可核验的准确率、F1、人工胜率或 1.5B/7B 对比 benchmark 数字。

### 4.4 7B 训练与图片/聊天风格模型仍未正式验证

- 7B QLoRA 文档只记录了 RTX 4060 Laptop 8GB 的一次小样本 smoke test
  （4 条训练、2 条验证、16 token 生成），不是完整训练或质量评估；完整 epoch
  预计数小时至数十小时。
- 截图分类器是主动学习基线，文档称服务器类人工样本只有约 63 张；低置信度
  结果必须人工复核，不能用来自动确认标签。
- 群聊风格 LoRA 是独立产物，不是事实模型；自动指标只检查训练是否生效，
  自然度、内部梗、安全和隐私仍需人工审查。

### 4.5 版本、旧模块和文档漂移

- 知识快照基于 GTNH 2.9.0 / 2.9.0b2 时期数据；游戏更新后配方、结构、译名、
  电压和机器机制可能变化，必须重新抓取/核对 NEI 和 Wiki。
- `README.md` 同时保留了早期项目规划、问答设计、群聊学习和旧模块说明；
  实际 v12 入口以 `scripts/qqbot_simulator.py` 和
  `src/base_advisor/unified_runtime.py` 为准。旧 QuestionNLP、语义路由头、
  AE 访问头、0.6B 和多 LoRA 属于历史产物，不应重新接回默认链路。
- Bundle 生成时工作区是 dirty working tree；本公开快照按 bundle 索引恢复，
  不代表原始私有工作区没有未公开的修改。

### 4.6 隐私、脱敏和许可风险

- Bundle 不含真实 QQ 号、群聊原文、玩家存档、截图、反馈数据库、API Key
  或模型权重；9 个文件做了分布脱敏（群号、个人 QQ 目录和本机用户名替换）。
- 真实部署前仍需审计日志、缓存、截图和用户输入；不要把真实群聊或玩家数据
  重新提交到公开仓库。
- `DATA-LICENSE.md`、`NOTICE` 和 `ACKNOWLEDGEMENTS.md` 必须随公开副本保留；
  不要删除来源 manifest 或把整个仓库标成单一 MIT 商业许可。

## 5. 适用输入与预期降级

**较适合**：

- “EBF 太慢怎么办？”、“部装要多少方块？”、“抽奖机是什么？”这类 Wiki/机制
  问题；
- “如果当前是 HV，想上某配方，先检查什么？”这类明确给出前提的条件化问题；
- 提供明确数量/任务文本后的确定性计算和来源说明。

**应降级或拒绝**：

- 没有 AE 快照却问“我现在有多少青金石粉？”——应说明无法确认实时库存；
- 没有当前任务进度却要求“下一步唯一最优路线”——应询问状态或给条件分支；
- 要求编造 Wiki 页面、修改客户端、绕过机制、公开他人进度或自动下单——应拒绝；
- 超出 GTNH 2.9 范围的版本/模组问题——应说明知识快照不覆盖，不能假装确定。

## 6. 许可、归属与引用

- 项目原创软件/脚本/测试：`LICENSE`（MIT）。
- 分层数据、Wiki 和适配器说明：`DATA-LICENSE.md` 与 `NOTICE`。
- 社区、Wiki 编辑者、Qwen、开源依赖和 Vibe Coding 工具致谢：
  `ACKNOWLEDGEMENTS.md`。
- 底座模型：`Qwen/Qwen2.5-1.5B-Instruct`，Apache License 2.0；本仓库不重分发
  底座权重。
- GTNH 英文 Wiki：除非页面另有说明，CC BY-SA 4.0；中文 Wiki 混有
  CC BY-NC-SA 3.0、CC BY-SA 3.0 等来源条款。具体以原始页面和 `knowledge/`
  manifest 为准。

如需引用本公开版本，请同时保留项目名、Vibe Coding 声明、许可分层和数据来源
链接；不要只引用模型名而省略“本项目是 AI 辅助生成的实验原型、权重未随本仓库
分发、适配器受非商业数据许可约束”这些条件。

## 7. 一句话结论

> **这是一个 Vibe Coding 的 GTNH QQBot 单适配器研究原型：上层能力是“检索 +
> 条件化中文建议”，下层边界是“缺少权重/知识快照/实时状态就不运行，具体事实
> 必须可追溯，不能保证最优或最新”；当前仓库公开的是可复现代码、边界说明和
> 已知问题，而不是已经完成全面评测的商用模型。**

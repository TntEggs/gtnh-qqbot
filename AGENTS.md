# AGENTS.md

本文件是仓库内 AI 编码代理的工作约定。开始修改前先阅读本文件和 `README.md`；
两者冲突时以本文件为准，并同步修正文档中的过时说明。

## 项目目标

本项目是一个基于 OneBot 消息语义的 GTNH 群聊助手原型。核心能力不是通用百科
问答，而是把以下三类信息分开处理：

1. 客观知识：本地 Wiki 快照、结构化实体、别名和配方索引。
2. 当前状态：AE 库存、聊天信号、截图分类结果。
3. 行动建议：先做确定性路由和规划，再生成可追溯、带条件分支的中文回答。

当前实际入口是 `scripts/qqbot_simulator.py`，Windows 快捷启动脚本为
`start_qqbot_sim_v12.bat`。v12 只加载 `Qwen2.5-1.5B-Instruct` 和一个
`adapters/gtnh` LoRA，不再加载 QuestionNLP、语义路由头、群聊领域分类器、
AE 访问头、0.6B 模型或旧多 LoRA。项目仍以本地模拟为主，不应在未获明确授权时
连接真实 QQ 主号或执行外部写操作。

## 先做这些检查

1. 查看 `git status --short`，保留并避开与当前任务无关的已有修改。
2. 阅读将要修改的模块、相邻模块和对应测试，不要只按 README 中的规划目录猜测
   实现。
3. 明确任务属于知识检索、状态读取、路由规划、输出格式、群聊/图片处理还是训练
   数据构建；一次只解决一个边界清晰的问题。
4. 修改行为前先补测试；纯文档或配置修改可只做针对性验证。
5. 不执行会删除模型、数据、缓存或用户文件的命令，除非目标已明确确认。

## 目录地图

- `src/api/`：只读本地 HTTP API，暴露 AE 库存查询和补货建议。
- `src/integrations/`：AE 数据源客户端、缓存和错误转换。
- `src/tools/`：确定性的库存归一化、匹配和补货建议。
- `src/base_advisor/unified_runtime.py`：v12 单模型编排入口，完整读取当前消息和
  最近上下文，检索中英文 Wiki 后调用唯一 LoRA。
- `src/base_advisor/runtime.py`、`router.py`、`task_router.py`、
  `semantic_router.py`、`question_nlp.py`：历史兼容代码，v12 模拟器和发布包
  不导入或加载。不要把这些模块重新接回单模型调用链。
- `src/base_advisor/planning.py`：候选计划生成与输出验证。
- `src/base_advisor/wiki_snapshot.py`、`wiki_catalog.py`、`recipe_service.py`：离线
  Wiki、别名、结构和配方访问。
- `src/perception/`：聊天分类、图片分类、截图检测及幂等收件箱。
- `src/chat_style/`：群聊风格数据清洗、提示词和 LoRA 推理封装。
- `scripts/`：模拟器、训练、数据构建、评测和其他维护入口。
- `tests/`：默认离线的 pytest 测试集。
- `knowledge/`：本地结构化知识快照。大体积快照不一定纳入 Git。
- `models/`、`datasets/`、`dist/`、`.cache/`：实验产物、权重、训练数据和打包
  结果；默认不提交。

README 中的“规划目录”是早期设计稿，可能与当前目录不完全一致；以上列表以代码
现状为准。不要为了匹配设计稿而进行无关的大规模搬迁。

## 开发命令

项目目前没有统一的 `pyproject.toml`。依赖按任务从以下文件中安装，并优先复用
现有环境：

```text
requirements-image.txt
requirements-lora.txt
requirements-ml.txt
```

Windows PowerShell 下运行测试时，先设置与启动脚本一致的 BLAS 环境变量：

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTHONWARNINGS = "ignore::FutureWarning"
python -m pytest tests -q
```

快速验证单个模块：

```powershell
python -m pytest tests/test_advisor_architecture.py -q
python -m pytest tests/test_ae_inventory.py -q
```

启动本地模拟器：

```powershell
.\start_qqbot_sim_v12.bat
```

v12 机制题、Wiki 题和工艺提速题固定不读取 AE。旧只读 AE 适配 API 仅供历史
兼容测试，不属于当前单模型入口：

```powershell
python -m scripts.ae_inventory_api
```

当前基线共有 206 个测试。提交前至少运行受影响测试；涉及路由、运行时、证据
链或公共工具时运行完整测试集。测试不得依赖真实 QQ、公网 Wiki、AE 服务或可用
GPU；外部调用必须 mock，或跳过并说明原因。

## 实现约束

### 事实与建议

- 不编造 Wiki 标题、配方、数量、机制或版本信息。回答中的具体事实应能追溯到
  本次检索结果、结构化知识记录或用户明确提供的状态。
- 缺失、冲突或过期状态必须显式标为未知，并给出条件分支；不得把旧快照当作
  当前 AE 状态。
- 未知实体、模糊命中或缺少额定数量时必须返回 `missing`、`ambiguous` 或
  `unknown` 一类明确结果，不得猜测。
- v12 单模型可以直接生成自然语言答案，但回答必须经过完整问题帧、Wiki 证据、
  用户指令和置信度复核，不能靠局部关键词提前截断。工具调用和实时状态数据仍
  必须使用结构化契约。
- 面向用户的回答保持中文、短而可执行；内部代码标识使用稳定的英文 snake_case。

### 路由与状态

- v12 不运行独立 NLP 分类器，也不因某个关键词局部命中而提前截断问题。完整
  句子、用户前提、限制和后续追问一起交给单模型；关键词只用于 Wiki 候选和
  AE 安全门，不能直接生成最终答案。
- 用户明确表示“不要看 AE/库存”时，全链路不得读取 AE，也不得用旧状态补答。
- AE 接口只读。禁止提交合成订单、修改游戏状态或绕过访问控制。
- 群聊和状态按 `server_id`、`group_id`、`user_id` 隔离；消息 ID 和图片哈希用于
  幂等去重。
- 群聊提取结果只能作为候选信号，未经确认不得覆盖当前状态。

### 代码风格

- 使用 Python 3.11+ 语法；当前代码采用类型注解、`dataclass`、`pathlib` 和标准库
  优先的实现方式。
- 新增依赖前先检查标准库和现有依赖能否解决，并在变更说明中写明必要性和
  替代方案。
- 保持函数职责单一。确定性业务逻辑与模型推理分开，便于离线测试。
- 修改输出格式时同步检查 `response_format.py`、运行时渲染和 QQ 回复测试。
- 修复 bug 时增加能复现该 bug 的回归测试，不要只修改实现。

## 隐私与仓库卫生

- 禁止提交 `.env`、API Key、Token、真实 QQ 号、原始 QuestProgress 存档、原始群聊
  文本、玩家截图或可识别个人的数据。
- `datasets/` 可能包含真实群聊衍生数据，`data/` 包含运行时状态，均不得进入
  Git。测试所需样本应使用合成或彻底脱敏的 fixture。
- 本项目明确属于 Vibe Coding：修改许可、README 或发布包时必须保留 AI 参与
  开发说明，不得把它表述为完全人工手写。
- 不得删除或弱化 `NOTICE`、`DATA-LICENSE.md`、`ACKNOWLEDGEMENTS.md`、来源
  manifest 和底座模型许可；MIT 只覆盖原创代码，不能用于重新授权 Wiki 数据
  或训练适配器。
- 不手工修改 `dist/`、`.cache/`、模型权重或自动生成的数据集来“修复测试”；应
  修改生成脚本或源数据流程。
- 大文件应通过明确的发布渠道分发，不直接提交到普通 Git 历史。确有需要时，
  先与仓库维护者确认 Git LFS 或 Release 方案。

## Git 工作流

- 默认分支使用 `main`。功能或修复分支使用 `codex/<简短主题>`。
- 提交前检查 `git diff` 和 `git status --short`，确认没有密钥、运行数据或无关
  产物。
- 提交信息使用 Conventional Commits：
  `feat:`、`fix:`、`test:`、`docs:`、`chore:`、`refactor:`。
- 一个提交只表达一个逻辑变更。不要为了“整理仓库”顺手重排大量无关代码。
- 只有在任务明确要求或用户已授权时，才创建远程仓库、推送、打标签或改写历史。
- 不得使用 `git reset --hard`、强制推送或删除他人修改来清理工作区。

## 完成标准

交付前说明：

1. 改了什么，行为为何更正确或更安全。
2. 运行了哪些测试/命令，结果如何。
3. 哪些验证因缺少模型、网络或外部服务而未执行。
4. 是否仍有已知限制、兼容性问题或需要人工确认的数据。

能通过测试但违反事实溯源、隐私边界或只读约束的改动，不算完成。

"""Package the trained LoRA and its QQBot integration for later import."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entries(root: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    return entries


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def sanitized_dataset_manifest(source: Path) -> str:
    """Keep reproducibility metadata without local private-data paths."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("bank"):
        payload["bank"] = Path(str(payload["bank"])).name
    nlp = payload.get("nlp", {})
    if isinstance(nlp, dict) and nlp.get("directory"):
        nlp["directory"] = "datasets/question_bank_nlp_v1"
    lora = payload.get("knowledge_lora", {})
    if isinstance(lora, dict):
        if lora.get("directory"):
            lora["directory"] = "datasets/gtnh_knowledge_v9_qq_wiki"
        if lora.get("qq_chat_source"):
            lora["qq_chat_source"] = (
                "local_private_dataset_not_packaged"
            )
    payload["packaging_redaction"] = {
        "absolute_local_paths_removed": True,
        "raw_chat_excluded": True,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def portable_local_path(value: str) -> str:
    normalized = str(value or "").replace("\\", "/")
    for marker in ("/datasets/", "/models/", "/.cache/"):
        if marker in normalized:
            return normalized[normalized.index(marker) + 1 :]
    if len(normalized) > 2 and normalized[1:3] == ":/":
        return Path(normalized).name
    return normalized


def sanitize_adapter_metrics(root: Path) -> None:
    for path in root.rglob("training_metrics.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("base_model", "dataset_dir", "resume_adapter"):
            if payload.get(key):
                payload[key] = portable_local_path(str(payload[key]))
        write_text(
            path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_knowledge_lora_v6_local_qwen3",
    )
    parser.add_argument(
        "--style-adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_qq_chat_style_lora_v3_qwen3",
    )
    parser.add_argument(
        "--reasoning-adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_reasoning_lora_v2_1p5b",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets" / "gtnh_knowledge_local_v1",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "dist",
    )
    parser.add_argument("--name", default="gtnh_qqbot_dual_lora_v6_local")
    args = parser.parse_args()

    package_dir = args.outdir / args.name
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    adapters_dir = package_dir / "adapters"
    shutil.copytree(args.adapter_dir, adapters_dir / "knowledge")
    shutil.copytree(args.style_adapter_dir, adapters_dir / "style")
    if args.reasoning_adapter_dir.is_dir():
        shutil.copytree(
            args.reasoning_adapter_dir,
            adapters_dir / "reasoning",
        )
    sanitize_adapter_metrics(adapters_dir)
    shutil.copy2(ROOT / "src" / "base_advisor" / "runtime.py", package_dir / "base_advisor_runtime.py")
    shutil.copy2(ROOT / "src" / "base_advisor" / "__init__.py", package_dir / "base_advisor_init.py")
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "prompts.py",
        package_dir / "base_advisor_prompts.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "localization.py",
        package_dir / "base_advisor_localization.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "question_nlp.py",
        package_dir / "base_advisor_question_nlp.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "reasoning_tool.py",
        package_dir / "base_advisor_reasoning_tool.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "response_format.py",
        package_dir / "base_advisor_response_format.py",
    )
    shutil.copy2(ROOT / "src" / "base_advisor" / "router.py", package_dir / "base_advisor_router.py")
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "task_router.py",
        package_dir / "base_advisor_task_router.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "base_state.py",
        package_dir / "base_advisor_base_state.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "recipe_service.py",
        package_dir / "base_advisor_recipe_service.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "planning.py",
        package_dir / "base_advisor_planning.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "semantic_router.py",
        package_dir / "base_advisor_semantic_router.py",
    )
    shutil.copy2(ROOT / "src" / "base_advisor" / "wiki.py", package_dir / "base_advisor_wiki.py")
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "wiki_snapshot.py",
        package_dir / "base_advisor_wiki_snapshot.py",
    )
    shutil.copy2(
        ROOT / "src" / "base_advisor" / "wiki_catalog.py",
        package_dir / "base_advisor_wiki_catalog.py",
    )
    shutil.copy2(
        ROOT / "src" / "tools" / "gtnh_calculator.py",
        package_dir / "gtnh_calculator.py",
    )
    shutil.copy2(
        ROOT / "src" / "tools" / "gtnh_calculator_registry.py",
        package_dir / "gtnh_calculator_registry.py",
    )
    (package_dir / "router").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "models" / "gtnh_semantic_router_v1.npz",
        package_dir / "router" / "gtnh_semantic_router_v1.npz",
    )
    shutil.copy2(
        ROOT / "models" / "gtnh_semantic_router_v1.metrics.json",
        package_dir / "router" / "gtnh_semantic_router_v1.metrics.json",
    )
    (package_dir / "nlp").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "models" / "gtnh_question_nlp_v1.pt",
        package_dir / "nlp" / "gtnh_question_nlp_v1.pt",
    )
    shutil.copy2(
        ROOT / "models" / "gtnh_question_nlp_v1.metrics.json",
        package_dir / "nlp" / "gtnh_question_nlp_v1.metrics.json",
    )
    (package_dir / "classifiers").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "models" / "gtnh_chat_classifier.joblib",
        package_dir / "classifiers" / "gtnh_chat_classifier.joblib",
    )
    shutil.copy2(
        ROOT / "models" / "gtnh_chat_classifier.metrics.json",
        package_dir / "classifiers" / "gtnh_chat_classifier.metrics.json",
    )
    shutil.copy2(
        ROOT / "models" / "gtnh_screenshot_classifier.pt",
        package_dir / "classifiers" / "gtnh_screenshot_classifier.pt",
    )
    shutil.copy2(
        ROOT / "models" / "gtnh_screenshot_classifier.metrics.json",
        package_dir / "classifiers" / "gtnh_screenshot_classifier.metrics.json",
    )
    (package_dir / "training").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "scripts" / "train_semantic_router.py",
        package_dir / "training" / "train_semantic_router.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "build_wiki_snapshot.py",
        package_dir / "training" / "build_wiki_snapshot.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "build_localization_corpus.py",
        package_dir / "training" / "build_localization_corpus.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "build_local_knowledge_dataset.py",
        package_dir / "training" / "build_local_knowledge_dataset.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "train_question_nlp.py",
        package_dir / "training" / "train_question_nlp.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "evaluate_evidence_reasoning.py",
        package_dir / "training" / "evaluate_evidence_reasoning.py",
    )
    shutil.copy2(
        ROOT / "scripts" / "export_player_feedback.py",
        package_dir / "training" / "export_player_feedback.py",
    )
    for filename in ("dataset_manifest.json",):
        source = args.dataset_dir / filename
        if not source.is_file():
            continue
        destination = package_dir / "training" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_text(destination, sanitized_dataset_manifest(source))
    ae_snapshot = args.dataset_dir / "ae_snapshot_capture.json"
    if ae_snapshot.is_file():
        destination = package_dir / "training" / ae_snapshot.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ae_snapshot, destination)
    knowledge_dir = package_dir / "knowledge"
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "docs" / "knowledge" / "gtnh_power_generation_by_stage.md",
        knowledge_dir / "gtnh_power_generation_by_stage.md",
    )
    shutil.copy2(
        ROOT / "docs" / "gtnh-2.9.0-large-machines-mechanics.md",
        knowledge_dir / "gtnh-2.9.0-large-machines-mechanics.md",
    )
    shutil.copy2(
        ROOT / "docs" / "knowledge" / "GTNH_2.9.0_星门规则_基地建设门规.md",
        knowledge_dir / "GTNH_2.9.0_星门规则_基地建设门规.md",
    )
    shutil.copy2(
        ROOT / "knowledge" / "gtnh_quick_facts.json",
        knowledge_dir / "gtnh_quick_facts.json",
    )
    shutil.copy2(
        ROOT / "knowledge" / "wiki_learned.md",
        knowledge_dir / "wiki_learned.md",
    )
    shutil.copy2(
        ROOT / "knowledge" / "wiki_snapshot.jsonl",
        knowledge_dir / "wiki_snapshot.jsonl",
    )
    shutil.copy2(
        ROOT / "knowledge" / "wiki_snapshot_manifest.json",
        knowledge_dir / "wiki_snapshot_manifest.json",
    )
    shutil.copy2(
        ROOT / "knowledge" / "wiki_zh_snapshot.jsonl",
        knowledge_dir / "wiki_zh_snapshot.jsonl",
    )
    shutil.copy2(
        ROOT / "knowledge" / "wiki_zh_snapshot_manifest.json",
        knowledge_dir / "wiki_zh_snapshot_manifest.json",
    )
    shutil.copy2(
        ROOT / "knowledge" / "gtnh_localization.jsonl",
        knowledge_dir / "gtnh_localization.jsonl",
    )
    shutil.copy2(
        ROOT / "knowledge" / "gtnh_localization_manifest.json",
        knowledge_dir / "gtnh_localization_manifest.json",
    )
    for filename in (
        "gtnh_wiki_entities.jsonl",
        "gtnh_wiki_multiblocks.jsonl",
        "gtnh_wiki_aliases.jsonl",
        "gtnh_wiki_catalog_manifest.json",
        "gtnh_block_dictionary.jsonl",
        "gtnh_block_aliases.jsonl",
        "gtnh_block_dictionary_manifest.json",
        "gtnh_calculators.json",
        "wiki_multiblock_category_index.json",
    ):
        shutil.copy2(ROOT / "knowledge" / filename, knowledge_dir / filename)
    (package_dir / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "docs" / "advisor-architecture.md",
        package_dir / "docs" / "advisor-architecture.md",
    )
    shutil.copy2(
        ROOT / "docs" / "wiki-data-snapshot.md",
        package_dir / "docs" / "wiki-data-snapshot.md",
    )

    write_text(
        package_dir / "requirements-lora.txt",
        "\n".join(
            [
                "accelerate>=1.10,<2",
                "bitsandbytes>=0.48,<1",
                "huggingface_hub>=0.34,<2",
                "modelscope>=1.40,<2",
                "numpy>=2,<3",
                "peft>=0.17,<1",
                "safetensors>=0.5,<1",
                "torch>=2.6,<3",
                "transformers>=4.55,<5",
                "",
            ]
        ),
    )
    write_text(
        package_dir / "install_model.ps1",
        """param(
    [string]$BaseDir = "$PSScriptRoot\\base_model\\Qwen3-0.6B",
    [string]$ReasoningBaseDir = "$PSScriptRoot\\base_model\\Qwen2.5-1.5B-Instruct"
)

python -m pip install -r (Join-Path $PSScriptRoot "requirements-lora.txt")
if (-not (Test-Path -LiteralPath (Join-Path $BaseDir "config.json"))) {
    modelscope download --model Qwen/Qwen3-0.6B --local_dir $BaseDir
}
if (-not (Test-Path -LiteralPath (Join-Path $ReasoningBaseDir "config.json"))) {
    modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir $ReasoningBaseDir
}
""",
    )
    write_text(
        package_dir / "example_qqbot.py",
        """from pathlib import Path

from src.base_advisor.runtime import BaseSituationAdvisor

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent

advisor = BaseSituationAdvisor(
    base_model_dir=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
    reasoning_model_dir=ROOT / ".cache" / "base_models" / "Qwen2.5-1.5B-Instruct",
    reasoning_adapter_dir=PACKAGE / "adapters" / "reasoning",
    adapter_dir=PACKAGE / "adapters" / "knowledge",
    style_adapter_dir=PACKAGE / "adapters" / "style",
    chat_model_path=PACKAGE / "classifiers" / "gtnh_chat_classifier.joblib",
    image_model_path=PACKAGE / "classifiers" / "gtnh_screenshot_classifier.pt",
    semantic_router_path=PACKAGE / "router" / "gtnh_semantic_router_v1.npz",
    question_nlp_path=PACKAGE / "nlp" / "gtnh_question_nlp_v1.pt",
    wiki_catalog_dir=PACKAGE / "knowledge",
    wiki_snapshot_path=[
        PACKAGE / "knowledge" / "wiki_zh_snapshot.jsonl",
        PACKAGE / "knowledge" / "wiki_snapshot.jsonl",
    ],
)

result = advisor.diagnose(
    text="基地最近老跳电，下一步先做什么？",
    context_before=["矿物处理线最近一直开着"],
    requirements=[
        {"query": "氖", "required": 100000, "unit": "mB"},
    ],
)
print(result["raw"])
""",
    )
    write_text(
        package_dir / "README.md",
        r"""# GTNH QQBot 多 LoRA

## 调用契约

每次 `BaseSituationAdvisor.diagnose(...)` 先执行问题路由：

1. 个人库存、材料缺口、基地当前状态：刷新 AE 后诊断；
2. 通用机器参数、配方、机制：直接查询静态知识，不扫描 AE。
3. 与 GTNH 无关的内容：使用底座模型正常聊天。

路由首先保留显式的“不读取 AE”约束，然后使用独立训练的字符 n-gram
小模型区分 GTNH/日常聊天、问题任务和 `access_ae/no_access_ae` 访问策略；
低置信度时才回退语义向量分类头。访问策略会在路由中返回策略、置信度和
“规则/模型”判定来源，便于排查提示词不生效的问题。
语义融合权重为完整问题帧 `0.45`、语义向量分类器 `0.35`、小 NLP `0.10`、
关键词规则 `0.10`；小 NLP 直接路由门槛为 `0.82`，完整问题帧、
句子前提和明确实时 cue 优先。小 NLP 判成 inventory/planning/mixed 但句子
没有实时信号时不会触发 AE，路由中的 `semantic_fusion` 会记录覆盖依据。
知识任务不再由单个实体、`process` 或问法正则强制改写；关键词规则只保留
AE 访问、显式库存和实时状态安全门。
`process` 是独立知识类别，负责“烧太久、加工慢、如何提速、缩短时间”等
工艺优化问题；它和机器结构、电压等 `mechanics` 分开，但两者都不访问 AE。
运行时生成 `gtnh_route_trace.v1`，按实体、意图、实时数据门和证据优先级
分步记录判断依据；该轨迹只用于审计和防止早期截断，不会展示给用户。
回答前还会生成 `qwen_question_frame.v1`，逐从句读取前提、问题、比较、
禁止项和后续追问。关键词只用于找知识候选，不能直接决定答案；多问句漏答
后半句会被审稿器拒绝并重写。
用户要求还会形成 `gtnh_user_instruction_contract.v1`，逐项检查先给结论、
句数、列表、具体步骤、不反问、禁止提及机器和不读取 AE；违反时按指令 ID
重写，并把 `instruction_compliance` 记入反馈数据。
所有非闲聊回答都会记录 `wiki_consultation`：知识题先查公开 Wiki，计算器题
也先留下 Wiki 咨询记录，在线失败再回退本地结构化资料。`hallucination_guard`
会把无法由本轮证据支持的实体、数值、机制和因果作为内部失败原因重写，最多
三次；用户只会看到最终答案。
推理模型使用受控采样产生不同表达，但净水线等高风险问题会附带
`required_review_terms`。总控、120 秒周期、禁止普通超频、并行、成功率、
数据棒、覆盖板、输入输出和调试模式等必需事实缺失时会内部重写；全部候选失败
后才使用结构化回退。
下游 Qwen 调用还会使用 `qwen_reasoning_plan.v1` 内部工具：按任务类型生成
实体解析、证据优先级和回答约束，并在生成后检查中文输出、动作优先和实时状态
边界。首次答案低于 0.80 时带失败原因重新生成，最多尝试三次；仍低于阈值才回退。
知识、库存和基地类回答会在正文后空两行追加固定“AI 提醒”和最多四条参考资料；
格式器会去重，普通闲聊不追加。
每条机器人回答最后都会追加 1–5 档玩家反馈提示。用户可在模拟器回复
`/feedback 4 [可选原因]`（也支持 `/评分`、`/反馈`），系统会把问题、回答、
路由、评分和原因追加到本地 `data/player_feedback.jsonl`。运行
`training/export_player_feedback.py` 可导出 4–5 分 SFT 候选和低分复核集；
1–2 分同时导出为偏好训练的 negative candidate；必须补充 chosen 正确回答后
才能组成 DPO 训练对，不会把错误回答直接作为 SFT 目标。反馈文件不会进入发布包。
常见数值计算由确定性 Python 工具和版本化计算器注册表完成。当前本地包含
EBF 炉温、能量折扣、完美/有损超频和最终耗时计算；机器产速、并行、产线规划、
功率、束流、污染、中子、AAL 和反应堆等计算会路由到相应 Wiki 页面或外部工具。
模型只负责识别问题类型和解释结果，不承担精确算术。
常用 Wiki 缩写和玩家别名会归一为中文全名及英文页面名，例如
“大冰箱 → Vacuum Freezer”“部装 → Component Assembly Line”
“EBF → Electric Blast Furnace”“DTPF → Dimensionally Transcendent Plasma Forge”。
群聊领域判断还融合高精度 GTNH 术语、最近上下文和真实 QQ 群分类概率，
用于纠正“AE又断了”“工业高炉停了吗”这类小模型单独误判为日常的短句。
该判断只影响被 `@`、回复机器人或私信后的回答，不会主动回复未点名的群消息。
每次问题会先检查本地 GTNH 快速事实；命中后把知识卡作为本轮证据，而不是
直接照抄。优先由 1.5B 证据推理 LoRA 生成“结论—依据—下一步”，再交给
0.6B 知识适配器复核；复述证据、遗漏比较对象、与问题前提矛盾或增加证据外
机制都会退回重写，最后才回退到已核对知识卡。客观知识在线优先查询 GTNH Wiki，
断网后回退结构化本地 Wiki、快速事实和知识 LoRA。

实时调用还会生成 `base_state.v1`、`recipe_lookup` 和 `plan_candidates`。
模型输出由 `PlanVerifier` 检查候选 ID、证据 ID 和状态可用性；验证失败时
回退到确定性候选，不直接采用不可信回答。

需要 AE 时才执行：

1. 刷新 AE 库存快照；
2. 对本次聊天执行 GTNH/日常二分类；
3. 若提供图片，执行截图分类和私人维度检测；
4. 将以上结果作为本轮 `base_observation` 注入 LoRA；
5. 不调用 GTNH 详解服务。GTNH 2.9.x 机制只作为静态约束。

AE 或识别服务失败时，观测块会标记 `available=false`，LoRA 必须保守降级，不能使用上一轮状态冒充实时数据。纯知识问题则明确标记 `ae_inventory.called=false`。
用户明确说“不看 AE/不查库存”时，本轮硬性设置 `scan_ae=false`，不会调用 AE；
状态不足时只追问阶段、卡点产线和供电情况，不会用泛化的 Wiki 条目冒充基地规划。
禁用 AE 由通用约束关系识别，支持“不用读取AE”“别从库存里查”“AE 不用刷新”
等不同语序，同时排除元问题和普通库存查询。

`adapters/knowledge` 是 Qwen3-0.6B 的 GTNH 知识 LoRA；`adapters/style`
是群聊语言风格 LoRA；`adapters/reasoning` 是 Qwen2.5-1.5B 的证据推理
LoRA。普通聊天保持轻量，客观知识由推理 LoRA 使用检索证据合成答案。

`knowledge/` 包含各阶段发电路线、2.9.0 大型机器与产线机制、基地建设门规、快速事实表，以及 Wiki 自动学习记录。本地 MD 未命中时会尝试联网查询 GTNH Wiki，并把可用结果追加到 `wiki_learned.md`，相同结果不会重复写入。
其中 `wiki_zh_snapshot.jsonl` 和 `wiki_snapshot.jsonl` 是经过浏览器验证会话
导出的中英文 Wiki 本地快照。
客观知识检索会优先使用这份快照，避免 QQBot 运行时被 Cloudflare 拦截；
快照未命中时才尝试在线阅读，并最终回退知识 LoRA。

## 安装

```powershell
.\install_model.ps1
pip install -r requirements-lora.txt
```

基础模型：`Qwen/Qwen3-0.6B` 负责路由、知识召回和群聊；可选的
`Qwen/Qwen2.5-1.5B-Instruct` 负责证据推理。两个模型都使用 4-bit NF4，
推理模型按需加载。若主机已有模型缓存，可通过 `base_model_dir` 和
`reasoning_model_dir` 指向已有目录。

## QQBot 接入

将 `adapters/` 放到 QQBot 的模型目录，并调用仓库中的
`src.base_advisor.runtime.BaseSituationAdvisor`。示例：

```python
result = advisor.diagnose(
    text=message_text,
    context_before=recent_messages,
    image_path=image_path,
    requirements=[
        {"query": "钛", "required": 64, "unit": "item"},
    ],
)
```

返回值为：

```json
{
  "observation": {},
  "raw": "{...}",
  "diagnosis": {},
  "parse_ok": true
}
```

## 能力边界

- 图片分类器只识别 GTNH/Minecraft 与私人维度地板，不识别具体机器结构。
- AE 接口只读，不提交合成订单。
- LoRA 不替代 Wiki 精确数值核查，也不读取 QuestProgress。
- 无 AE 或无聊天输入时应显式展示降级状态。
- 客观问题不扫描 AE；本地知识未命中才联网查询 Wiki。
- Wiki 自动学习只记录官方 Wiki 域名结果，并对重复条目去重。
""",
    )

    manifest = {
        "schema": "gtnh_qqbot_lora_package.v1",
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": {
            "huggingface": "Qwen/Qwen3-0.6B",
            "modelscope": "Qwen/Qwen3-0.6B",
            "precision": "bfloat16",
            "reasoning": {
                "huggingface": "Qwen/Qwen2.5-1.5B-Instruct",
                "modelscope": "Qwen/Qwen2.5-1.5B-Instruct",
                "precision": "bfloat16_4bit",
                "optional": True,
            },
        },
        "adapters": {
            "knowledge": {
                "format": "peft_lora",
                "directory": "adapters/knowledge",
            },
            "style": {
                "format": "peft_lora",
                "directory": "adapters/style",
            },
            "reasoning": {
                "format": "peft_lora",
                "directory": "adapters/reasoning",
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            },
        },
        "service_contract": {
            "preflight": "small_nlp_with_semantic_fallback",
            "route_trace": "gtnh_route_trace.v1",
            "qwen_reasoning_tool": {
                "plan_schema": "qwen_reasoning_plan.v1",
                "post_generation_review": True,
                "confidence_threshold": 0.8,
                "max_attempts": 3,
                "max_retries": 2,
                "show_internal_trace": False,
                "reasoning_backend": {
                    "preferred": "qwen2.5_1.5b_grounded_lora",
                    "fallback": "qwen3_0.6b_evidence_synthesis",
                    "copy_detection": True,
                    "unsupported_claim_check": True,
                    "comparison_entity_check": True,
                },
            },
            "response_format": {
                "ai_notice": True,
                "references": True,
                "max_references": 4,
                "applies_to": [
                    "knowledge",
                    "inventory",
                    "live_ae",
                    "base_advice",
                ],
            },
            "alias_resolution": {
                "source": "knowledge/gtnh_localization.jsonl",
                "common_aliases": {
                    "大冰箱": "Vacuum Freezer",
                    "部装": "Component Assembly Line",
                    "EBF": "Electric Blast Furnace",
                    "DTPF": "Dimensionally Transcendent Plasma Forge",
                },
            },
            "structured_wiki_catalog": {
                "multiblocks": "knowledge/gtnh_wiki_multiblocks.jsonl",
                "aliases": "knowledge/gtnh_wiki_aliases.jsonl",
                "block_aliases": "knowledge/gtnh_block_aliases.jsonl",
                "structure_priority": "component_rows_before_raw_snapshot",
                "structure_field": "components",
            },
            "deterministic_calculators": {
                "local": {
                    "ebf_overclock": "gtnh_calculator.py",
                },
                "registry": "knowledge/gtnh_calculators.json",
                "registry_code": "gtnh_calculator_registry.py",
                "inputs": [
                    "recipe_tier",
                    "recipe_eu_t",
                    "recipe_seconds",
                    "recipe_heat_k",
                    "coil",
                    "energy_hatches",
                ],
                "missing_input_policy": "ask_or_report_missing_do_not_guess",
                "resolve_policy": "specific_alias_before_catalog",
            },
            "semantic_router": {
                "path": "router/gtnh_semantic_router_v1.npz",
                "keyword_rules": False,
            },
            "question_nlp": {
                "path": "nlp/gtnh_question_nlp_v1.pt",
                "model": "hashed character n-gram neural classifier",
                "purpose_prompt": True,
                "task_head": [
                    "casual",
                    "inventory",
                    "mechanics",
                    "mixed",
                    "planning",
                    "process",
                    "recipe",
                ],
                "domain_head": ["casual", "gtnh"],
                "ae_access_head": ["access_ae", "no_access_ae"],
            },
            "group_topic_gate": {
                "path": "classifiers/gtnh_chat_classifier.joblib",
                "signals": [
                    "small_nlp_domain",
                    "high_precision_gtnh_anchors",
                    "contextual_followup",
                    "real_group_probability",
                ],
                "unsolicited_group_reply": False,
            },
            "task_types": [
                "mechanics",
                "process",
                "recipe",
                "inventory",
                "planning",
                "mixed",
                "casual",
            ],
            "primary_intents": [
                "inventory_query",
                "base_advice",
                "knowledge_fact",
                "casual_chat",
                "mixed",
            ],
            "state_schema": "base_state.v1",
            "planning": [
                "deterministic_candidates",
                "plan_verification",
                "conditional_fallback",
            ],
            "subjective": [
                "ae_inventory_refresh",
                "chat_recognition",
                "image_recognition_if_present",
                "server_status",
                "machine_status",
            ],
            "when_ae_required": [
                "ae_inventory_refresh",
                "chat_recognition",
                "image_recognition_if_present",
            ],
            "when_user_disables_ae": [
                "scan_ae=false",
                "chat_recognition",
                "image_recognition_if_present",
                "base_advice_without_inventory_claims",
            ],
            "when_knowledge_only": [
                "static_knowledge_lookup",
                "local_wiki_snapshot",
                "online_gtnh_wiki_if_missing",
                "append_result_to_knowledge/wiki_learned.md",
            ],
            "not_called": ["gtnh_detail"],
        },
        "static_knowledge": [
            {
                "path": "knowledge/gtnh_power_generation_by_stage.md",
                "sha256": sha256(
                    ROOT / "docs" / "knowledge" / "gtnh_power_generation_by_stage.md"
                ),
            },
            {
                "path": "knowledge/gtnh-2.9.0-large-machines-mechanics.md",
                "sha256": sha256(
                    ROOT / "docs" / "gtnh-2.9.0-large-machines-mechanics.md"
                ),
            },
            {
                "path": "knowledge/GTNH_2.9.0_星门规则_基地建设门规.md",
                "sha256": sha256(
                    ROOT / "docs" / "knowledge" / "GTNH_2.9.0_星门规则_基地建设门规.md"
                ),
            },
            {
                "path": "knowledge/gtnh_quick_facts.json",
                "sha256": sha256(ROOT / "knowledge" / "gtnh_quick_facts.json"),
            },
            {
                "path": "knowledge/gtnh_calculators.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_calculators.json"
                ),
            },
            {
                "path": "knowledge/wiki_learned.md",
                "sha256": sha256(ROOT / "knowledge" / "wiki_learned.md"),
            },
            {
                "path": "knowledge/wiki_snapshot.jsonl",
                "sha256": sha256(ROOT / "knowledge" / "wiki_snapshot.jsonl"),
            },
            {
                "path": "knowledge/wiki_snapshot_manifest.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "wiki_snapshot_manifest.json"
                ),
            },
            {
                "path": "knowledge/wiki_zh_snapshot.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "wiki_zh_snapshot.jsonl"
                ),
            },
            {
                "path": "knowledge/wiki_zh_snapshot_manifest.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "wiki_zh_snapshot_manifest.json"
                ),
            },
            {
                "path": "knowledge/gtnh_localization.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_localization.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_localization_manifest.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_localization_manifest.json"
                ),
            },
            {
                "path": "knowledge/gtnh_wiki_entities.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_wiki_entities.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_wiki_multiblocks.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_wiki_multiblocks.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_wiki_aliases.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_wiki_aliases.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_wiki_catalog_manifest.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_wiki_catalog_manifest.json"
                ),
            },
            {
                "path": "knowledge/gtnh_block_dictionary.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_block_dictionary.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_block_aliases.jsonl",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_block_aliases.jsonl"
                ),
            },
            {
                "path": "knowledge/gtnh_block_dictionary_manifest.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "gtnh_block_dictionary_manifest.json"
                ),
            },
            {
                "path": "knowledge/wiki_multiblock_category_index.json",
                "sha256": sha256(
                    ROOT / "knowledge" / "wiki_multiblock_category_index.json"
                ),
            },
        ],
        "entrypoint": "src.base_advisor.runtime.BaseSituationAdvisor",
        "files": file_entries(package_dir),
    }
    write_text(
        package_dir / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    (package_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in manifest["files"]),
        encoding="utf-8",
    )

    archive = args.outdir / f"{args.name}.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(package_dir.parent))

    result = {
        "package_dir": str(package_dir),
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
        "manifest": manifest,
    }
    write_text(args.outdir / f"{args.name}.package.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

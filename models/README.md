# GTNH 模型目录

## 当前部署

当前目标模型是一个专用的单一适配器：

- 底座：`Qwen/Qwen2.5-1.5B-Instruct`
- 本地底座：`.cache/base_models/Qwen2.5-1.5B-Instruct`
- 新训练适配器：`models/gtnh_unified_lora_v1_1p5b`
- 运行时适配器：`dist/gtnh_unified_1p5b_v1/adapters/gtnh`
- 数据：`datasets/gtnh_unified_wiki_v1`
- 启动：`start_qqbot_sim_v12.bat`（根目录）

这个适配器从 Qwen2.5-1.5B-Instruct 创建，不恢复旧知识、风格或推理适配器。
训练源覆盖全部 5,751 个中文 Wiki 页面和 992 个英文 Wiki 页面，共 6,743 页，
没有跳过页面。

运行时只保留一个模型和一个适配器。QuestionNLP、语义路由头、群聊领域分类器、
AE 访问头、Qwen3-0.6B 和旧多 LoRA 不进入 v12 或其发布包。

## 数据切分

`datasets/gtnh_unified_wiki_v1/dataset_manifest.json` 记录来源哈希和完整计数：

- 训练实体页：5,474
- 验证实体页：1,269
- 训练样本：10,948
- 验证样本：2,538
- 测试：0

每个页面产生直接回忆和带证据两种样本。同一页面的所有样本使用同一个
规范化标题哈希切分，验证集不参与训练。

## 重新训练

```powershell
python scripts\train_base_situation_lora.py `
  --dataset-dir datasets\gtnh_unified_wiki_v1 `
  --base-model .cache\base_models\Qwen2.5-1.5B-Instruct `
  --output-dir models\gtnh_unified_lora_v1_1p5b `
  --max-length 768 `
  --epochs 1 `
  --lr 1e-4 `
  --batch-size 1 `
  --gradient-accumulation 8 `
  --seed 20261204
```

不要传入 `--resume-adapter`，否则会把旧模型状态带回，不再是从头创建的新适配器。

## 发布包

```powershell
python scripts\package_unified_gtnh_model.py `
  --adapter-dir models\gtnh_unified_lora_v1_1p5b `
  --dataset-dir datasets\gtnh_unified_wiki_v1 `
  --name gtnh_unified_1p5b_v1
```

发布包只包含 `adapters/gtnh`、单模型运行时、中英文 Wiki 快照和启动所需文件。

## 许可与发布

本项目是 Vibe Coding 项目：代码、训练/数据处理脚本和文档由 AI 编码代理在
人类审查下生成。发布仓库或模型包时不得删除根目录的 `NOTICE` 和
`DATA-LICENSE.md`，也不得把 Wiki 数据或适配器整体声明为 MIT。

- 原创代码：MIT。
- Wiki 快照与派生索引：保留英文 Wiki CC BY-SA 4.0、中文 Wiki
  CC BY-NC-SA 3.0/CC BY-SA 3.0 等来源许可。
- 底座模型：Qwen2.5/Qwen3 Apache-2.0；发布时保留底座名称和许可。
- 本项目适配器：非商业研究、学习和个人使用；如要商用，须另行完成数据授权。

完整说明见根目录 `NOTICE` 与 `DATA-LICENSE.md`。GTNH 社区、Wiki 编辑者、
Qwen 团队、开源依赖、测试玩家和 Vibe Coding 工具的致谢见
`ACKNOWLEDGEMENTS.md`；致谢不代表其为本项目背书。

## 7B 全量数据实验链路

仓库另外提供 `datasets/gtnh_full_v1` 的统一数据构建器和
`models/gtnh_7b_lora_v1` 的 QLoRA 输出位置。数据包含全部中英文 Wiki 页面、
BetterQuesting 任务、计算器注册表、本地 GTNH Markdown、QQ 高置信问答和
1,000 道测试题。

```powershell
python scripts\build_full_gtnh_dataset.py `
  --output datasets\gtnh_full_v1

powershell -ExecutionPolicy Bypass -File scripts\install_7b_base.ps1
powershell -ExecutionPolicy Bypass -File scripts\train_7b_lora_4060.ps1
```

训练脚本的 `7b-8gb` 档位使用 4-bit NF4、512 token、batch 1、梯度累积 16、
gradient checkpointing 和仅 attention 的 LoRA。训练完成后可用
`launchers\experimental\start_qqbot_sim_v13_7b.bat` 在 12GB 显卡上做 4-bit 推理。

该 7B 链路是实验入口，v12 的 1.5B 仍是当前默认基线。完整说明见
`docs/full-dataset-and-7b-qlora.md`。

如果主机只有 3GB 可用 RAM，先用 `scripts/reshard_safetensors.py` 把 7B
底座重分成 1GB 分片，再给训练脚本加 `-LowRam`。这会把整个数据集张量的
预分配改为按 batch 即时 tokenize，代价是完整训练耗时约增加一倍。

## 旧模型

目录中保留的 0.6B、多 LoRA、QuestionNLP 和分类器文件是历史训练产物，
v12 的模拟器与发布包不会加载它们。它们不能与新适配器同时挂载，也不应复制到
`dist/gtnh_unified_1p5b_v1`。

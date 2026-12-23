# GTNH 全量数据集与 7B QLoRA

该流程把本地已保存的中英文 Wiki 快照、BetterQuesting 任务、计算器注册表、
本地 Markdown、QQ 高置信问答和 1,000 题测试集合并为一个训练集。它不尝试绕过
Cloudflare、Turnstile 或站点鉴权；Wiki 更新继续使用已通过正常浏览器会话导出的
快照。

## 数据构建

```powershell
python scripts\build_full_gtnh_dataset.py `
  --output datasets\gtnh_full_v1
```

默认来源：

- `knowledge/wiki_zh_snapshot.jsonl` 和 `knowledge/wiki_snapshot.jsonl`
- `knowledge/gtnh_wiki_entities.jsonl`
- `knowledge/gtnh_wiki_multiblocks.jsonl`
- `knowledge/gtnh_quick_facts.json`
- `knowledge/gtnh_calculators.json`
- 本地 GTNH 2.9.0b2 BetterQuesting 任务文件
- 仓库中的 GTNH Markdown
- `outputs/qq_qa_dataset/high_quality.jsonl`
- 1,000 道玩家问题测试集

输出的 `dataset_manifest.json` 记录所有来源哈希、页面覆盖、来源级计数、
去重数量和训练/验证比例。同一 Wiki 页面、结构化实体和多方块记录使用相同的
规范化标题分组，不会出现在不同切分中。

## 8GB RTX 4060 训练

先安装 7B 底座：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_7b_base.ps1
```

建议先跑极小显存 smoke test：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_7b_lora_4060.ps1 `
  -MaxTrain 4 -MaxValidation 2
```

确认没有 OOM，再删除 smoke-test 输出目录并启动完整训练：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_7b_lora_4060.ps1
```

2026-12-04 在 RTX 4060 Laptop 8GB 上的实测结果：

- 7B 4-bit 底座加载成功，LoRA 可训练参数为 5,046,272。
- 4 条训练、2 条验证完成一次优化更新，耗时 19.1 秒（不含模型加载）。
- 同一路径加载适配器后生成 16 个 token 成功，峰值约 5.2GB 已分配显存。

全量数据当前为 45,339 条训练和 11,335 条验证。按 smoke test 的吞吐估算，
一个完整 epoch 是数十小时级别，而不是几分钟。正式训练前应关闭占用显存的
浏览器、游戏和其他创作软件，并保证笔记本散热与电源稳定。

## 仅有 3GB 可用主机内存

12GB 显存足够训练 7B 4-bit LoRA，但原始模型包含约 4GB 的 safetensors
分片。若主机只剩 3GB 可用内存，先把底座重分成约 1GB 分片：

```powershell
python scripts\reshard_safetensors.py `
  --source .cache\base_models\Qwen2.5-7B-Instruct `
  --output .cache\base_models\Qwen2.5-7B-Instruct-1g-shards `
  --max-shard-gb 1.0
```

然后用低 RAM 模式训练：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_7b_lora_4060.ps1 `
  -BaseModel .cache\base_models\Qwen2.5-7B-Instruct-1g-shards `
  -OutputDir models\gtnh_7b_lora_v1 `
  -LowRam
```

`-LowRam` 不再为整个数据集预创建 token 张量，而是每个 batch 即时
tokenize；`low_cpu_mem_usage=True` 和 1GB 权重分片避免一次性把大分片载入
主机内存。代价是 CPU tokenization 会让训练更慢，实测小样本训练耗时约增加
一倍。

同一组 4 条训练、2 条验证样本的实测对比：

- 普通模式：19.1 秒
- `-LowRam` + 1GB 分片：39.8 秒

因此全量单 epoch 在 3GB 可用 RAM 下预计约 70–100 小时；训练 10,000 条、
验证 2,000 条约 17–22 小时。

如果 GTNH 服务器必须持续占用 13GB RAM，先只训练一部分样本验证流程：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_7b_lora_4060.ps1 `
  -BaseModel .cache\base_models\Qwen2.5-7B-Instruct-1g-shards `
  -OutputDir models\gtnh_7b_lora_trial `
  -LowRam -MaxTrain 10000
```

最稳妥的方式仍然是在训练期间暂停 GTNH 服务器，释放 13GB RAM。

`7b-8gb` 档位使用：

- 4-bit NF4 双重量化
- 512 token 截断
- batch size 1
- gradient accumulation 16
- gradient checkpointing
- LoRA `r=8`、`alpha=16`
- 仅训练 attention 的 `q_proj/k_proj/v_proj/o_proj`

这些设置优先保证 8GB 笔记本显卡可运行，不代表完整数据集一个 epoch 很快。
训练时间取决于平均 token 数和散热功耗。

## RTX 3060 12GB 推理

训练完成后运行：

```text
launchers\experimental\start_qqbot_sim_v13_7b.bat
```

运行时使用同一 7B 底座的 4-bit NF4 量化权重和 `models/gtnh_7b_lora_v1`
适配器。若首次加载显存不足，先把 `UnifiedGTNHAdvisor.max_input_tokens`
从 6144 降到 4096；不要切换到 8-bit 底座。

# QQ 群语言风格 LoRA

这条流程从原始群聊记录生成隐私清洗后的“上下文 -> 下一条回复”数据，再训练
Qwen2.5-1.5B 的 PEFT LoRA 适配器。目标是匹配群聊整体语言风格，不识别或克隆
某个群友。

## 1. 构建数据

```powershell
python scripts\build_chat_style_dataset.py
```

默认输入：

```text
datasets/gtnh_qq_REDACTED_QQ_GROUP_binary/chat_binary_dataset.jsonl
```

默认输出：

```text
datasets/gtnh_qq_chat_style_lora/
  train.jsonl
  validation.jsonl
  test.jsonl
  dataset_manifest.json
  README.md
```

每条 JSONL 记录包含与其他 SFT 工具兼容的 `messages`：

1. system：要求短、口语化、直接接群聊；
2. user：最近 1–6 条匿名群聊上下文；
3. assistant：真实下一条群回复。

训练只对 assistant 计算损失。发送者昵称映射成“群友A/B/C”，QQ 号、@、链接、
邮箱、文件名、媒体 ID、机器人公告和转发占位不会进入回复目标。超长上下文会
截断，原会话块划分保持不变。

## 2. 训练

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python scripts\train_chat_style_lora.py
```

默认配置：

- 基础模型：`.cache/base_models/Qwen2.5-1.5B-Instruct`
- 4-bit NF4 QLoRA
- rank 32 / alpha 64
- 320 token 上限
- 1 epoch，学习率 `1.5e-4`
- 从 5,050 条训练集中随机保留 2,000 条；验证 486 条；测试 438 条

RTX 4060 Laptop 8 GB 上峰值显存保持在约 7.7 GB。若显存不足，可先降低
`--batch-size`，或把 `--max-length` 调到 320。

如需用全量训练集重训，运行：

```powershell
python scripts\train_chat_style_lora.py --max-train 0
```

## 3. 评估

```powershell
python scripts\evaluate_chat_style_lora.py
```

评估同时报告：

- 基础模型与适配器在留出集 completion 上的 loss；
- 固定提示下的 base/adapter 对照生成；
- 回复长度、单行率、emoji 率、客服腔短语命中率。

自动指标只用于排查训练是否生效。群聊风格是否自然、是否包含不合适的内部梗，
仍需要群主人工抽样复核。

## 4. 打包

```powershell
python scripts\package_chat_style_lora.py
```

输出：

```text
dist/gtnh_qq_chat_style_lora_v1/
dist/gtnh_qq_chat_style_lora_v1.zip
dist/gtnh_qq_chat_style_lora_v1.package.json
```

包内包含适配器、推理入口、基础模型安装脚本、训练/评估报告、README、文件
校验和。基础模型权重不重复放入包中。

## 使用边界

- 风格 LoRA 不等于事实模型。GTNH 数值和配方仍走 Wiki 或知识/诊断模块。
- 部署时必须另加群规、敏感词、人身攻击和隐私过滤。
- 不建议让模型知道或复述真实群友身份，也不应把该适配器用于冒充个人。

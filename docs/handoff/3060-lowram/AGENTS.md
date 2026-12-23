# AGENT.md

你是这台 RTX 3060 12GB 训练机上的编码代理。目标是在约 3GB 可用主机 RAM
的条件下完成 GTNH 7B QLoRA 训练，不要重新抓取 Wiki，也不要尝试绕过
Cloudflare、Turnstile 或任何站点访问控制。

## 当前任务

1. 检查 `datasets/gtnh_full_v1/train.jsonl` 和 `validation.jsonl` 存在且非空。
2. 安装 `requirements-lora.txt`。
3. 先在空闲环境运行 4 条训练、2 条验证的 smoke test。
4. smoke test 通过后再启动试训，默认建议 5,000 条训练和 1,000 条验证。
5. 只有用户明确要求时才启动全量长时间训练。

## 硬件边界

- 12GB GPU 显存用于 7B 4-bit 权重、LoRA、梯度和当前 batch。
- 约 3GB 主机 RAM 只用于 Python、tokenizer、当前 batch 和 1GB 模型分片。
- 必须使用 `-LowRam`，不得预先把整个数据集 tokenize 成张量。
- 必须使用重分片后的 1GB 模型，不得直接加载原始 4GB 分片。
- 训练时如果出现系统内存不足，优先停止 GTNH 服务器，而不是降低数据完整性。

## 命令

Smoke test：

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_smoke `
  -MaxTrain 4 `
  -MaxValidation 2
```

试训：

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_trial `
  -MaxTrain 5000 `
  -MaxValidation 1000
```

## 禁止事项

- 不提交模型权重、训练数据、原始 QQ 消息或运行时数据库。
- 不删除已经训练好的适配器或用户数据。
- 不用 `git reset --hard`、强制推送或覆盖无关修改。
- 不降低验证集比例来人为改善指标。
- 不在未确认 loss 和内存稳定性时直接启动全量训练。

## 完成标准

- `tests/test_lora_training_truncation.py` 和
  `tests/test_reshard_safetensors.py` 通过。
- smoke test 生成 `adapter_model.safetensors` 和 `training_metrics.json`。
- 汇报实际训练条数、验证条数、耗时、loss、峰值显存和系统 RAM 余量。

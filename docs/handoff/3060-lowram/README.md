# GTNH 3060 低 RAM 训练包

该包面向 RTX 3060 12GB 显存、约 3GB 可用主机 RAM 的环境，训练
`Qwen2.5-7B-Instruct + LoRA`。包含已经构建好的 GTNH 数据集，不需要重新抓取
Wiki。

## 内容

- `datasets/gtnh_full_v1/`：45,339 条训练、11,335 条验证及来源清单
- `scripts/train_7b_lora_3060_lowram.ps1`：一键下载、重分片和低 RAM 训练
- `scripts/train_base_situation_lora.py`：流式 tokenization QLoRA 训练器
- `scripts/reshard_safetensors.py`：把 4GB 权重分片重分为 1GB
- `scripts/install_7b_base.ps1`：通过 ModelScope 下载官方 7B 底座
- `tests/`：低 RAM 和重分片回归测试
- `docs/full-dataset-and-7b-qlora.md`：数据集、训练和硬件说明

模型权重不包含在 ZIP 中。接收机会下载约 14.2GB 的底座，再生成约 14.2GB
的 1GB 分片版本，因此需要预留至少 32GB 磁盘空间。

## 环境

- Windows + PowerShell
- Python 3.11–3.13
- NVIDIA 驱动、CUDA 可用的 PyTorch
- RTX 3060 12GB

安装依赖：

```powershell
python -m pip install -r requirements-lora.txt
```

若要运行包内测试：

```powershell
python -m pip install -r requirements-test.txt
```

## 先跑 smoke test

关闭占用 GPU 的浏览器、游戏和创作软件，保留 GTNH 服务器也可以先试：

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_smoke `
  -MaxTrain 4 `
  -MaxValidation 2
```

首次运行会：

1. 通过 ModelScope 下载 `Qwen2.5-7B-Instruct`
2. 流式重分成 16 个约 1GB 的 safetensors
3. 使用 4-bit NF4、512 token、batch 1、gradient checkpointing 和 LoRA
4. 只 tokenize 当前 batch，不把整个数据集变成张量

## 建议试训

先训练 5,000 条、验证 1,000 条：

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_trial `
  -MaxTrain 5000 `
  -MaxValidation 1000
```

预计 9–12 小时。确认 loss、显存和系统 RAM 稳定后再全量训练。

## 全量训练

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_v1
```

低 RAM 全量单 epoch 预计 70–100 小时。若训练期间可以暂停占用 13GB RAM 的
GTNH 服务器，改用 `scripts\train_7b_lora_4060.ps1` 的普通模式可降至约
36–42 小时。

## 断点续训

训练中断后：

```powershell
powershell -ExecutionPolicy Bypass -File `
  scripts\train_7b_lora_3060_lowram.ps1 `
  -OutputDir models\gtnh_7b_lora_v1 `
  -ResumeAdapter models\gtnh_7b_lora_v1
```

## 验证

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:TOKENIZERS_PARALLELISM = "false"
python -m pytest tests -q
```

数据包含 Wiki 衍生文本和 QQ 衍生问答，只应在获得授权的本地环境使用，不应
公开再分发。模型和 Wiki 内容继续受各自许可证约束。

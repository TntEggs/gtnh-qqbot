"""Package the trained QQ group style LoRA for distribution."""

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
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_qq_chat_style_lora_v1",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets" / "gtnh_qq_chat_style_lora",
    )
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--outdir", type=Path, default=ROOT / "dist")
    parser.add_argument("--name", default="gtnh_qq_chat_style_lora_v1")
    args = parser.parse_args()

    evaluation = args.evaluation or args.adapter_dir / "evaluation.json"
    package_dir = args.outdir / args.name
    if package_dir.exists():
        resolved = package_dir.resolve()
        expected_parent = (args.outdir / args.name).resolve().parent
        if resolved.parent != expected_parent or resolved.name != args.name:
            raise RuntimeError(f"Refusing to replace unexpected path: {resolved}")
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    shutil.copytree(args.adapter_dir, package_dir / "adapter")
    shutil.copytree(
        ROOT / "src" / "chat_style",
        package_dir / "chat_style",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (package_dir / "training").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.dataset_dir / "dataset_manifest.json", package_dir / "training" / "dataset_manifest.json")
    if evaluation.is_file():
        shutil.copy2(evaluation, package_dir / "training" / "evaluation.json")

    metrics_path = args.adapter_dir / "training_metrics.json"
    training_metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.is_file()
        else {}
    )
    evaluation_payload = (
        json.loads(evaluation.read_text(encoding="utf-8"))
        if evaluation.is_file()
        else {}
    )
    trained_examples = training_metrics.get("train_examples", "unknown")

    write_text(
        package_dir / "requirements-lora.txt",
        "\n".join(
            [
                "accelerate>=1.10,<2",
                "bitsandbytes>=0.48,<1",
                "huggingface_hub>=0.34,<2",
                "modelscope>=1.40,<2",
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
    [string]$BaseDir = "$PSScriptRoot\\base_model\\Qwen2.5-1.5B-Instruct"
)

if (Test-Path -LiteralPath (Join-Path $BaseDir "config.json")) {
    Write-Output "Base model already present: $BaseDir"
    exit 0
}

python -m pip install -r (Join-Path $PSScriptRoot "requirements-lora.txt")
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir $BaseDir
""",
    )
    write_text(
        package_dir / "example_qqbot.py",
        """from pathlib import Path

from chat_style.runtime import ChatStyleGenerator

PACKAGE = Path(__file__).resolve().parent
generator = ChatStyleGenerator(
    base_model_dir=PACKAGE / "base_model" / "Qwen2.5-1.5B-Instruct",
    adapter_dir=PACKAGE / "adapter",
)

reply = generator.reply(
    ["今晚还开服吗", "应该能开吧", "那几点"],
    seed=42,
)
print(reply)
""",
    )
    write_text(
        package_dir / "README.md",
        rf"""# GTNH QQ 群聊天风格 LoRA v1

基于群聊记录训练的中文 QQ 群语言风格适配器。学习对象是群聊整体口吻，不绑定发送者身份。

## 特点

- 基础模型：`Qwen/Qwen2.5-1.5B-Instruct`
- 适配器：PEFT LoRA，4-bit NF4 推理可直接放入约 8 GB 显存
- 输出：一条短群聊回复，不解释、不列建议、不使用客服腔
- 数据：本次使用 {trained_examples} 条训练样本；验证/测试按原会话块隔离
- 隐私：昵称、QQ 号、@、链接、邮箱和媒体文件 ID 不进入训练目标

## 安装

```powershell
.\install_model.ps1
```

也可把 `base_model_dir` 指向已有的 Qwen2.5-1.5B-Instruct 缓存。

## 使用

```python
from chat_style.runtime import ChatStyleGenerator

generator = ChatStyleGenerator(
    base_model_dir="base_model/Qwen2.5-1.5B-Instruct",
    adapter_dir="adapter",
)
reply = generator.reply(
    context=["今晚开服吗", "应该能开", "那几点"],
    max_new_tokens=48,
    temperature=0.85,
    seed=42,
)
print(reply)
```

`context` 可传最近几条群消息，最好保留原始顺序。模型只返回一条回复文本，不包含发送者名。

## 调参建议

- 想要更稳定：`temperature=0.7`
- 想要更像群聊随机接梗：`temperature=0.85–0.95`
- 单条回复建议 `max_new_tokens=32–64`
- 群友口吻短而碎，不建议把输出拼成客服式长段

## 边界

- 这是“群整体风格”LoRA，不是某个群友的数字克隆。
- 不保证事实正确；GTNH 技术问题仍需查询 Wiki 或使用基地诊断 LoRA。
- 训练语料含群内玩笑和情绪化表达，部署侧应自行添加敏感词、人身攻击和隐私过滤。
- `training/evaluation.json` 给出留出集损失和固定提示的 base/adapter 对照样本，上线前应人工复核。
""",
    )

    manifest = {
        "schema": "qqbot_chat_style_lora_package.v1",
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": {
            "huggingface": "Qwen/Qwen2.5-1.5B-Instruct",
            "modelscope": "Qwen/Qwen2.5-1.5B-Instruct",
            "load_in_4bit_supported": True,
        },
        "adapter": {
            "format": "peft_lora",
            "directory": "adapter",
            "rank": training_metrics.get("lora_rank"),
            "alpha": training_metrics.get("lora_alpha"),
        },
        "training": {
            "train_examples": training_metrics.get("train_examples"),
            "validation_examples": training_metrics.get("validation_examples"),
            "test_examples": training_metrics.get("test_examples"),
            "best_validation_loss": training_metrics.get("best_validation_loss"),
            "test_loss": training_metrics.get("test_loss"),
        },
        "evaluation": {
            "base_completion_loss": evaluation_payload.get("base_completion_loss"),
            "adapter_completion_loss": evaluation_payload.get(
                "adapter_completion_loss"
            ),
            "delta_loss": evaluation_payload.get("delta_loss"),
        },
        "entrypoint": "chat_style.runtime.ChatStyleGenerator",
        "files": file_entries(package_dir),
    }
    write_text(
        package_dir / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    manifest["files"] = file_entries(package_dir)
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
    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as handle:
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
    write_text(
        args.outdir / f"{args.name}.package.json",
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    print(
        json.dumps(
            {
                "package_dir": str(package_dir),
                "archive": str(archive),
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": result["archive_sha256"],
                "training": manifest["training"],
                "evaluation": manifest["evaluation"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

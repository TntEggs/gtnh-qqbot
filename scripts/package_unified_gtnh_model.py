"""Package the single-model GTNH Qwen adapter without legacy NLP artifacts."""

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


def write_text(path: Path, value: str, *, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8", newline=newline)


def copy_portable_text(source: Path, destination: Path) -> None:
    """Copy JSON/CSV data without embedding the builder's local username."""
    value = source.read_text(encoding="utf-8")
    value = value.replace(ROOT.as_posix(), ".")
    value = value.replace(str(ROOT), ".")
    write_text(destination, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=ROOT / "models" / "gtnh_unified_lora_v1_1p5b",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets" / "gtnh_unified_wiki_v1",
    )
    parser.add_argument("--outdir", type=Path, default=ROOT / "dist")
    parser.add_argument("--name", default="gtnh_unified_1p5b_v1")
    args = parser.parse_args()

    package = args.outdir / args.name
    if package.exists():
        shutil.rmtree(package)
    package.mkdir(parents=True)
    for filename in (
        "LICENSE",
        "NOTICE",
        "DATA-LICENSE.md",
        "ACKNOWLEDGEMENTS.md",
    ):
        source = ROOT / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required license file is missing: {source}")
        shutil.copy2(source, package / filename)
    shutil.copytree(args.adapter_dir, package / "adapters" / "gtnh")

    copied_sources = (
        "src/base_advisor/unified_runtime.py",
        "src/base_advisor/reasoning_tool.py",
        "src/base_advisor/response_format.py",
        "src/base_advisor/wiki_snapshot.py",
        "src/base_advisor/wiki_catalog.py",
        "src/base_advisor/localization.py",
        "src/tools/gtnh_calculator.py",
        "src/tools/gtnh_calculator_registry.py",
    )
    for relative in copied_sources:
        destination = package / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    write_text(package / "src" / "__init__.py", "")
    write_text(package / "src" / "base_advisor" / "__init__.py", "")
    write_text(package / "src" / "tools" / "__init__.py", "")
    simulator = package / "scripts" / "qqbot_simulator.py"
    simulator.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "scripts" / "qqbot_simulator.py", simulator)

    knowledge = package / "knowledge"
    knowledge.mkdir()
    for filename in (
        "gtnh_quick_facts.json",
        "gtnh_calculators.json",
        "gtnh_localization.jsonl",
        "gtnh_wiki_entities.jsonl",
        "gtnh_wiki_multiblocks.jsonl",
        "gtnh_wiki_aliases.jsonl",
        "gtnh_common_aliases.jsonl",
        "gtnh_block_dictionary.jsonl",
        "gtnh_block_aliases.jsonl",
        "wiki_zh_snapshot.jsonl",
        "wiki_snapshot.jsonl",
        "wiki_zh_snapshot_manifest.json",
        "wiki_snapshot_manifest.json",
        "gtnh_wiki_catalog_manifest.json",
        "gtnh_block_dictionary_manifest.json",
    ):
        source = ROOT / "knowledge" / filename
        if source.is_file():
            copy_portable_text(source, knowledge / filename)

    training = package / "training"
    training.mkdir()
    for source in (
        args.dataset_dir / "dataset_manifest.json",
        ROOT / "scripts" / "build_unified_gtnh_dataset.py",
        ROOT / "scripts" / "train_base_situation_lora.py",
    ):
        if source.is_file():
            shutil.copy2(source, training / source.name)

    write_text(
        package / "requirements.txt",
        "\n".join(
            [
                "accelerate>=1.10,<2",
                "bitsandbytes>=0.48,<1",
                "huggingface-hub>=0.30,<2",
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
        package / "start_qqbot_sim.bat",
        """@echo off
setlocal EnableExtensions
chcp 65001 >nul
title GTNH QQBot - Unified Qwen2.5-1.5B
cd /d "%~dp0"

set "KMP_DUPLICATE_LIB_OK=TRUE"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONWARNINGS=ignore::FutureWarning"
set "GTNH_BASE_MODEL=%CD%\\.cache\\base_models\\Qwen2.5-1.5B-Instruct"
set "GTNH_UNIFIED_ADAPTER=%CD%\\adapters\\gtnh"
set "GTNH_WIKI_CATALOG_DIR=%CD%\\knowledge"

python scripts\\qqbot_simulator.py --mode private
exit /b %ERRORLEVEL%
""",
        newline="\r\n",
    )
    write_text(
        package / "install_model.ps1",
        """$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$target = Join-Path $root ".cache\\base_models\\Qwen2.5-1.5B-Instruct"
python -m pip install -r (Join-Path $root "requirements.txt")
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', local_dir=r'$target')"
Write-Host "Base model installed at $target"
""",
    )
    write_text(
        package / "README.md",
        """# GTNH Unified Qwen2.5-1.5B

这是单一模型发布包。运行时只加载 Qwen2.5-1.5B 和
`adapters/gtnh`，不包含 QuestionNLP、语义路由头、领域分类器、
AE 访问分类头、0.6B 模型或旧多 LoRA。

知识回答使用完整中文和英文 Wiki 快照做本地检索，再由单模型回答。
训练数据直接来自 6,743 个 Wiki 页面；同一页面的样本固定在同一个
80/20 切分中。

## Vibe Coding 与许可

本项目是 Vibe Coding 项目，代码和数据处理脚本由 AI 编码代理在人类审查下
生成。原创代码采用 MIT；Wiki 数据保留来源许可，训练适配器仅限非商业研究和
个人学习。完整条款见包内 `NOTICE` 与 `DATA-LICENSE.md`。GTNH 社区、Wiki
编辑者、数据贡献者、Qwen 团队、开源依赖和维护者的致谢见
`ACKNOWLEDGEMENTS.md`；致谢不代表其为本项目背书。

## 启动

安装 `requirements.txt`，把 Qwen2.5-1.5B-Instruct 放到
`.cache/base_models/Qwen2.5-1.5B-Instruct`，然后运行
`start_qqbot_sim.bat`。脚本会从包内加载 `adapters/gtnh` 和
全量中英文 Wiki 快照。也可以先运行 `install_model.ps1` 下载底座模型。
""",
    )

    manifest = {
        "schema": "gtnh_unified_model_package.v1",
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "licenses": {
            "code": "MIT",
            "data": "source-specific; see DATA-LICENSE.md",
            "base_model": "Apache-2.0",
            "adapter": "non-commercial research and personal use",
        },
        "development": {
            "method": "vibe_coding",
            "ai_assisted": True,
            "human_reviewed": True,
            "notice": "NOTICE",
            "acknowledgements": "ACKNOWLEDGEMENTS.md",
        },
        "runtime": {
            "single_model": True,
            "nlp_removed": True,
            "legacy_question_nlp": False,
            "legacy_semantic_router": False,
            "legacy_chat_classifier": False,
            "legacy_multi_lora": False,
            "wiki_retrieval": "zh+en full snapshots",
        },
        "adapter": "adapters/gtnh",
        "community_aliases": {
            "path": "knowledge/gtnh_common_aliases.jsonl",
            "examples": {
                "大冰箱": "真空冷冻机",
                "部装": "部件装配线",
                "EBF": "工业高炉",
                "DTPF": "超维度等离子锻炉",
            },
        },
        "dataset": json.loads(
            (args.dataset_dir / "dataset_manifest.json").read_text(
                encoding="utf-8"
            )
        ),
        "files": file_entries(package),
    }
    write_text(
        package / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    write_text(
        package / "SHA256SUMS.txt",
        "".join(
            f"{entry['sha256']}  {entry['path']}\n"
            for entry in manifest["files"]
        ),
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
        for path in sorted(package.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(package.parent))
    result = {
        "package_dir": str(package),
        "archive": str(archive),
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
                "package_dir": str(package),
                "archive": str(archive),
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": result["archive_sha256"],
                "files": len(manifest["files"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Stream a model into smaller safetensors shards for low-RAM hosts."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file


def _source_files(source: Path) -> tuple[list[Path], dict[str, str], dict[str, Any]]:
    index_path = source / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(index.get("weight_map", {}))
        if not weight_map:
            raise ValueError("source index has no weight_map")
        files = sorted({source / filename for filename in weight_map.values()})
        return files, weight_map, dict(index.get("metadata", {}))
    single = source / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            "expected model.safetensors.index.json or model.safetensors"
        )
    with safe_open(single, framework="pt", device="cpu") as handle:
        weight_map = {key: single.name for key in handle.keys()}
    return [single], weight_map, {}


def reshard_model(
    source: Path,
    output: Path,
    *,
    max_shard_bytes: int,
) -> dict[str, Any]:
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_files, weight_map, source_metadata = _source_files(source)
    for path in source.iterdir():
        if (
            path.is_file()
            and path.suffix != ".safetensors"
            and path.name != "model.safetensors.index.json"
        ):
            shutil.copy2(path, output / path.name)

    by_source: dict[Path, list[str]] = {}
    for key, filename in weight_map.items():
        by_source.setdefault(source / filename, []).append(key)

    output_weight_map: dict[str, str] = {}
    shard_paths: list[str] = []
    total_size = 0
    tensor_count = 0
    current: dict[str, Any] = {}
    current_size = 0

    def flush() -> None:
        nonlocal current, current_size
        if not current:
            return
        filename = f"model-{len(shard_paths) + 1:05d}.safetensors"
        save_file(
            current,
            output / filename,
            metadata={"format": "pt"},
        )
        for key in current:
            output_weight_map[key] = filename
        shard_paths.append(filename)
        current = {}
        current_size = 0
        gc.collect()

    for source_path in source_files:
        with safe_open(source_path, framework="pt", device="cpu") as handle:
            keys = by_source.get(source_path, sorted(handle.keys()))
            available = set(handle.keys())
            for key in keys:
                if key not in available:
                    raise KeyError(f"{key} is missing from {source_path.name}")
                tensor = handle.get_tensor(key)
                tensor_bytes = tensor.numel() * tensor.element_size()
                if current and current_size + tensor_bytes > max_shard_bytes:
                    flush()
                current[key] = tensor
                current_size += tensor_bytes
                total_size += tensor_bytes
                tensor_count += 1
    flush()

    index = {
        "metadata": {
            **source_metadata,
            "total_size": total_size,
        },
        "weight_map": dict(sorted(output_weight_map.items())),
    }
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "gtnh_resharded_safetensors.v1",
        "source": str(source),
        "output": str(output),
        "max_shard_bytes": max_shard_bytes,
        "tensor_count": tensor_count,
        "total_size": total_size,
        "shards": shard_paths,
    }
    (output / "reshard_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-shard-gb", type=float, default=1.0)
    args = parser.parse_args()
    manifest = reshard_model(
        args.source,
        args.output,
        max_shard_bytes=int(args.max_shard_gb * 1024**3),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json

import torch
from safetensors.torch import load_file, save_file

from scripts.reshard_safetensors import reshard_model


def test_reshard_model_splits_weights_and_preserves_config(tmp_path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    save_file(
        {
            "a": torch.ones(1024, dtype=torch.float32),
            "b": torch.zeros(1024, dtype=torch.float32),
        },
        source / "model.safetensors",
        metadata={"format": "pt"},
    )
    (source / "config.json").write_text('{"model_type":"test"}\n', encoding="utf-8")
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 8192},
                "weight_map": {
                    "a": "model.safetensors",
                    "b": "model.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    manifest = reshard_model(
        source,
        output,
        max_shard_bytes=5000,
    )

    shards = sorted(output.glob("*.safetensors"))
    assert len(shards) == 2
    assert manifest["tensor_count"] == 2
    assert (output / "config.json").is_file()
    index = json.loads(
        (output / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert set(index["weight_map"]) == {"a", "b"}
    assert len(set(index["weight_map"].values())) == 2
    assert set(load_file(shards[0])) | set(load_file(shards[1])) == {"a", "b"}

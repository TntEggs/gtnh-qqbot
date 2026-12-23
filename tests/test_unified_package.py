from __future__ import annotations

import json
import sys
import zipfile

from scripts import package_unified_gtnh_model as packaging


def test_unified_package_contains_no_legacy_nlp(tmp_path, monkeypatch) -> None:
    root = tmp_path / "project"
    adapter = root / "models" / "adapter"
    dataset = root / "datasets" / "wiki"
    outdir = tmp_path / "dist"
    adapter.mkdir(parents=True)
    dataset.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (dataset / "dataset_manifest.json").write_text(
        json.dumps({"pages_used": 2}, ensure_ascii=False),
        encoding="utf-8",
    )
    for filename in (
        "LICENSE",
        "NOTICE",
        "DATA-LICENSE.md",
        "ACKNOWLEDGEMENTS.md",
    ):
        (root / filename).write_text(f"{filename} smoke test\n", encoding="utf-8")
    for relative in (
        "src/base_advisor/unified_runtime.py",
        "src/base_advisor/reasoning_tool.py",
        "src/base_advisor/response_format.py",
        "src/base_advisor/wiki_snapshot.py",
        "src/base_advisor/wiki_catalog.py",
        "src/base_advisor/localization.py",
        "src/tools/gtnh_calculator.py",
        "src/tools/gtnh_calculator_registry.py",
        "scripts/qqbot_simulator.py",
        "scripts/build_unified_gtnh_dataset.py",
        "scripts/train_base_situation_lora.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# package smoke test\n", encoding="utf-8")
    knowledge = root / "knowledge"
    knowledge.mkdir()
    (knowledge / "gtnh_quick_facts.json").write_text(
        json.dumps({"source": root.as_posix()}),
        encoding="utf-8",
    )
    (knowledge / "gtnh_common_aliases.jsonl").write_text(
        '{"alias":"大冰箱","target_title":"真空冷冻机"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(packaging, "ROOT", root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_unified_gtnh_model.py",
            "--adapter-dir",
            str(adapter),
            "--dataset-dir",
            str(dataset),
            "--outdir",
            str(outdir),
            "--name",
            "unified_smoke",
        ],
    )

    packaging.main()

    package = outdir / "unified_smoke"
    manifest = json.loads(
        (package / "manifest.json").read_text(encoding="utf-8")
    )
    paths = {entry["path"] for entry in manifest["files"]}

    assert manifest["runtime"]["single_model"] is True
    assert manifest["runtime"]["nlp_removed"] is True
    assert manifest["runtime"]["legacy_question_nlp"] is False
    assert manifest["development"]["method"] == "vibe_coding"
    assert manifest["licenses"]["code"] == "MIT"
    assert {
        "LICENSE",
        "NOTICE",
        "DATA-LICENSE.md",
        "ACKNOWLEDGEMENTS.md",
    } <= paths
    assert "adapters/gtnh/adapter_model.safetensors" in paths
    assert "src/base_advisor/unified_runtime.py" in paths
    assert "scripts/qqbot_simulator.py" in paths
    assert "start_qqbot_sim.bat" in paths
    assert not any(
        part in {"nlp", "router", "classifiers"}
        for path in paths
        for part in path.split("/")
    )
    assert not any(
        name in path
        for path in paths
        for name in (
            "question_nlp",
            "semantic_router",
            "chat_classifier",
            "Qwen3-0.6B",
        )
    )
    portable = (package / "knowledge" / "gtnh_quick_facts.json").read_text(
        encoding="utf-8"
    )
    assert root.as_posix() not in portable
    with zipfile.ZipFile(outdir / "unified_smoke.zip") as archive:
        assert "unified_smoke/adapters/gtnh/adapter_model.safetensors" in (
            archive.namelist()
        )

"""End-to-end smoke test for the packaged base-situation LoRA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.runtime import BaseSituationAdvisor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / ".cache" / "base_models" / "Qwen3-0.6B",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=ROOT / "dist" / "gtnh_qqbot_dual_lora_v5" / "adapters" / "knowledge",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
    )
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        candidates = sorted(
            (ROOT / "data" / "image_review" / "confirmed" / "minecraft_other").glob("*")
        )
        image_path = candidates[0] if candidates else None

    advisor = BaseSituationAdvisor(
        base_model_dir=args.base_model,
        adapter_dir=args.adapter,
        style_adapter_dir=ROOT / "dist" / "gtnh_qqbot_dual_lora_v5" / "adapters" / "style",
        chat_model_path=ROOT / "models" / "gtnh_chat_classifier.joblib",
        image_model_path=ROOT / "models" / "gtnh_screenshot_classifier.pt",
        device="cuda",
    )
    result = advisor.diagnose(
        text="现在到LuV了，聚变和等离子轮机下一步怎么接？基地最近老跳电，氖也可能不够。",
        context_before=["矿物处理和苯线最近一直开着"],
        image_path=image_path,
        requirements=[
            {"query": "氖", "required": 1_000_000_000_000, "unit": "mB"},
        ],
        max_new_tokens=args.max_new_tokens,
    )

    observation = result["observation"]
    diagnosis = result["diagnosis"]
    services = observation["services"]
    summary = {
        "parse_ok": result["parse_ok"],
        "stage_hint": diagnosis.get("diagnosis", {}).get("stage_hint"),
        "material_gaps": diagnosis.get("priority_action", {}).get("material_gaps", []),
        "service_flags": {
            name: {
                "called": state.get("called"),
                "available": state.get("available"),
                "refreshed": state.get("refreshed"),
            }
            for name, state in services.items()
        },
        "knowledge_headings": [
            item.get("heading")
            for item in diagnosis.get("static_guidance", [])
        ],
        "image_path": str(image_path) if image_path else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    assert result["parse_ok"], "LoRA output was not valid JSON"
    assert services["ae_inventory"]["called"] is True
    assert services["ae_inventory"]["refreshed"] is True
    assert services["chat_recognition"]["called"] is True
    assert services["gtnh_detail"]["called"] is False
    assert diagnosis["diagnosis"]["stage_hint"] == "LuV"
    gaps = diagnosis["priority_action"]["material_gaps"]
    assert any(gap.get("item") == "氖" for gap in gaps), "live AE gap was not attached"
    assert diagnosis.get("static_guidance"), "static Markdown guidance was not retrieved"
    if image_path is not None:
        assert services["image_recognition"]["called"] is True


if __name__ == "__main__":
    main()

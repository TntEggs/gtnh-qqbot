"""Interactive and non-interactive manual tests for the base LoRA package."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_advisor.runtime import BaseSituationAdvisor  # noqa: E402


def package_info() -> int:
    archive = ROOT / "dist" / "gtnh_qqbot_dual_lora_v5.zip"
    manifest_path = ROOT / "dist" / "gtnh_qqbot_dual_lora_v5" / "manifest.json"
    if not archive.is_file() or not manifest_path.is_file():
        print("LoRA package is incomplete.")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "package": str(archive),
                "bytes": archive.stat().st_size,
                "sha256": digest,
                "base_model": manifest.get("base_model"),
                "service_contract": manifest.get("service_contract"),
                "static_knowledge": manifest.get("static_knowledge"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def prompt_if_missing(value: str | None, message: str) -> str:
    if value:
        return value
    return input(message).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text")
    parser.add_argument("--context", action="append", default=[])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--required-query")
    parser.add_argument("--required", type=int)
    parser.add_argument("--unit", choices=("item", "mB"), default="item")
    parser.add_argument("--services-only", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--ask-image", action="store_true")
    parser.add_argument("--package-info", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    if args.package_info:
        return package_info()

    text = args.text
    image = args.image
    required_query = args.required_query
    required = args.required
    if args.interactive:
        text = prompt_if_missing(
            text,
            "请输入基地问题（直接回车使用“基地当前下一步先做什么？”）: ",
        )
        if not text:
            text = "基地当前下一步先做什么？"
        if args.ask_image:
            image_value = prompt_if_missing(
                str(image) if image else None,
                "请输入图片路径（直接回车跳过）: ",
            )
            image = Path(image_value) if image_value else None
        required_value = input(
            "要检查的 AE 物品名（直接回车跳过）: "
        ).strip()
        if required_value:
            required_query = required_value
            amount = input("需求数量（整数）: ").strip()
            required = int(amount)
            unit = input("单位 item/mB（直接回车 item）: ").strip()
            args.unit = unit or "item"

    if not text:
        print("A test question is required.")
        return 2

    requirements = []
    if required_query and required is not None:
        requirements.append(
            {
                "query": required_query,
                "required": required,
                "unit": args.unit,
            }
        )

    advisor = BaseSituationAdvisor(
        base_model_dir=ROOT
        / ".cache"
        / "base_models"
        / "Qwen3-0.6B",
        adapter_dir=ROOT / "dist" / "gtnh_qqbot_dual_lora_v5" / "adapters" / "knowledge",
        style_adapter_dir=ROOT / "dist" / "gtnh_qqbot_dual_lora_v5" / "adapters" / "style",
        chat_model_path=ROOT / "models" / "gtnh_chat_classifier.joblib",
        image_model_path=ROOT / "models" / "gtnh_screenshot_classifier.pt",
        device="cuda",
    )

    if args.services_only:
        observation = advisor.observe(
            text=text,
            context_before=args.context,
            image_path=image,
            requirements=requirements,
        )
        print(json.dumps(observation.as_dict(), ensure_ascii=False, indent=2))
        return 0

    result = advisor.diagnose(
        text=text,
        context_before=args.context,
        image_path=image,
        requirements=requirements,
        max_new_tokens=args.max_new_tokens,
    )
    payload = {
        "parse_ok": result["parse_ok"],
        "diagnosis": result["diagnosis"],
        "service_calls": {
            name: {
                "called": state.get("called"),
                "available": state.get("available"),
                "refreshed": state.get("refreshed"),
            }
            for name, state in result["observation"]["services"].items()
        },
        "raw_model_output": result["raw"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if result["parse_ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

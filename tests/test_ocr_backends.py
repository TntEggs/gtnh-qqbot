from __future__ import annotations

import sys
import types

import pytest
from PIL import Image

from src.perception.ocr_backends import RapidOcrEngine


def test_missing_package_raises_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    engine = RapidOcrEngine()

    with pytest.raises(RuntimeError, match="pip install rapidocr-onnxruntime"):
        engine.read(Image.new("RGB", (32, 32)), (0, 0, 32, 32))


def test_adapter_joins_high_confidence_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    class FakeRapidOCR:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def __call__(self, image: object) -> tuple[list[list[object]], float]:
            calls.append(image)
            return (
                [
                    [None, "第一行", 0.99],
                    [None, "第二行", 0.62],
                    [None, "不确定", 0.10],
                ],
                0.02,
            )

    fake_module = types.ModuleType("rapidocr_onnxruntime")
    fake_module.RapidOCR = FakeRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    engine = RapidOcrEngine(min_score=0.5)
    text = engine.read(Image.new("RGB", (40, 40), (255, 255, 255)), (0, 0, 40, 40))

    assert text == "第一行 第二行"
    assert len(calls) == 1


def test_adapter_returns_empty_without_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRapidOCR:
        def __init__(self, **kwargs: object) -> None:
            pass

        def __call__(self, image: object) -> tuple[None, float]:
            return None, 0.01

    fake_module = types.ModuleType("rapidocr_onnxruntime")
    fake_module.RapidOCR = FakeRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    engine = RapidOcrEngine()
    assert engine.read(Image.new("RGB", (10, 10)), (0, 0, 10, 10)) == ""

"""Optional OCR backends for screenshot parsing.

Backends import their heavy dependency lazily, so the default test suite and
the v12 runtime never require OCR packages.  Install one only on machines that
actually process screenshots:

    pip install rapidocr-onnxruntime
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .chat_screenshot import OcrEngine

__all__ = ["RapidOcrEngine"]


class RapidOcrEngine(OcrEngine):
    """Adapter for ``rapidocr_onnxruntime`` (PP-OCR ONNX, CPU friendly).

    The engine accepts an RGB crop and joins recognised lines with spaces.
    Lines below ``min_score`` are dropped instead of being guessed.
    """

    def __init__(self, *, min_score: float = 0.5, **engine_kwargs: Any) -> None:
        self.min_score = min_score
        self._engine_kwargs = engine_kwargs
        self._engine: Any = None

    def _load(self) -> Any:
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "群聊截图 OCR 需要 rapidocr_onnxruntime，"
                    "请先执行：pip install rapidocr-onnxruntime"
                ) from exc
            self._engine = RapidOCR(**self._engine_kwargs)
        return self._engine

    def read(self, image: Image.Image, region: tuple[int, int, int, int]) -> str:
        engine = self._load()
        crop = image.crop(region).convert("RGB")
        # RapidOCR expects BGR numpy arrays.
        bgr = np.asarray(crop, dtype=np.uint8)[:, :, ::-1]
        result, _ = engine(bgr)
        if not result:
            return ""
        lines: list[str] = []
        for item in result:
            if len(item) < 3:
                continue
            text = str(item[1] or "").strip()
            try:
                score = float(item[2])
            except (TypeError, ValueError):
                continue
            if text and score >= self.min_score:
                lines.append(text)
        return " ".join(lines)

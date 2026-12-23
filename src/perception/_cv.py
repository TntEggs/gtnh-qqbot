"""Lazy OpenCV import so modules can fail with a clear message."""

from __future__ import annotations

from typing import Any


def require_cv2() -> Any:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "该模块需要 OpenCV，请先安装 requirements-image.txt 中的 "
            "opencv-python-headless。"
        ) from exc
    return cv2

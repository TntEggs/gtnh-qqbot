"""Heuristic first-stage detector for likely screenshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageStat


@dataclass(frozen=True)
class ScreenshotAssessment:
    is_screenshot: bool
    is_uncertain: bool
    score: float
    width: int
    height: int
    edge_density: float
    color_diversity: float
    border_flatness: float
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        returned = asdict(self)
        returned["reasons"] = list(self.reasons)
        return returned


def _border_flatness(image: Image.Image) -> float:
    """Estimate how closely each edge resembles a solid UI or letterbox border."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width, _ = rgb.shape
    strip = max(2, min(height, width) // 80)
    strips = [
        rgb[:strip, :, :],
        rgb[-strip:, :, :],
        rgb[:, :strip, :],
        rgb[:, -strip:, :],
    ]
    scores: list[float] = []
    for region in strips:
        mean = region.reshape(-1, 3).mean(axis=0)
        distance = np.linalg.norm(region - mean, axis=2)
        scores.append(float((distance < 12).mean()))
    return max(scores)


def assess_screenshot(path: str | Path) -> ScreenshotAssessment:
    """Return a conservative screenshot assessment with an uncertainty band."""
    with Image.open(path) as source:
        source.load()
        width, height = source.size
        has_exif = bool(source.getexif())
        image = source.convert("RGB")
        image.thumbnail((640, 640))

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return ScreenshotAssessment(
            False, False, 0.0, width, height, 0.0, 0.0, 0.0, ("image_too_small",)
        )

    gradient_x = np.abs(np.diff(gray, axis=1))
    gradient_y = np.abs(np.diff(gray, axis=0))
    edge_density = float(
        (gradient_x.mean() + gradient_y.mean()) / 510.0
    )
    quantized = (np.asarray(image, dtype=np.uint8) // 16).astype(np.int16)
    packed = (
        quantized[:, :, 0] * 256 + quantized[:, :, 1] * 16 + quantized[:, :, 2]
    )
    color_diversity = float(len(np.unique(packed)) / packed.size)
    border_flatness = _border_flatness(image)
    saturation = float(
        ImageStat.Stat(image.convert("HSV")).mean[1] / 255.0
    )
    aspect_ratio = width / max(height, 1)

    score = 0.0
    reasons: list[str] = []
    if min(width, height) >= 320:
        score += 0.2
        reasons.append("reasonable_resolution")
    if max(width, height) >= 720:
        score += 0.1
        reasons.append("large_image")
    if Path(path).suffix.lower() == ".png":
        score += 0.15
        reasons.append("lossless_png")
    if 0.38 <= aspect_ratio <= 3.2:
        score += 0.1
        reasons.append("screen_like_aspect")
    if 0.006 <= edge_density <= 0.45:
        score += 0.2
        reasons.append("text_or_ui_edges")
    if color_diversity <= 0.22:
        score += 0.1
        reasons.append("limited_color_diversity")
    if border_flatness >= 0.35:
        score += 0.15
        reasons.append("flat_ui_border")
    if saturation <= 0.45:
        score += 0.05
        reasons.append("screen_like_saturation")
    if has_exif:
        score -= 0.25
        reasons.append("camera_exif")
    if min(width, height) < 220:
        score -= 0.45
        reasons.append("small_media")

    score = round(float(np.clip(score, 0.0, 1.0)), 4)
    is_screenshot = score >= 0.55
    is_uncertain = 0.35 <= score < 0.55
    return ScreenshotAssessment(
        is_screenshot=is_screenshot,
        is_uncertain=is_uncertain,
        score=score,
        width=width,
        height=height,
        edge_density=round(edge_density, 6),
        color_diversity=round(color_diversity, 6),
        border_flatness=round(border_flatness, 6),
        reasons=tuple(reasons),
    )

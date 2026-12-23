"""Detect the characteristic HV+ private-dimension floor from screenshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PrivateDimensionAssessment:
    is_private_dimension: bool
    is_uncertain: bool
    score: float
    black_ratio: float
    white_ratio: float
    floor_like_ratio: float
    grid_line_count: int
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        returned = asdict(self)
        returned["reasons"] = list(self.reasons)
        return returned


def assess_private_dimension(path: str | Path) -> PrivateDimensionAssessment:
    """Detect black roads around 3x3-chunk white concrete cells.

    The detector is intentionally conservative. A high score marks a clear
    match; all ambiguous Minecraft images remain for manual review.
    """
    import cv2

    with Image.open(path) as source:
        source.load()
        image = source.convert("RGB")
        image.thumbnail((960, 960))

    rgb = np.asarray(image, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    black_mask = (value <= 82) & (saturation <= 115)
    white_mask = (value >= 145) & (saturation <= 55)
    pixel_count = max(black_mask.size, 1)
    black_ratio = float(black_mask.sum() / pixel_count)
    white_ratio = float(white_mask.sum() / pixel_count)
    floor_like_ratio = black_ratio + white_ratio

    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 55, 135)
    min_length = max(35, int(min(rgb.shape[:2]) * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=38,
        minLineLength=min_length,
        maxLineGap=10,
    )
    grid_line_count = 0 if lines is None else len(lines)

    score = 0.0
    reasons: list[str] = []
    if 0.05 <= black_ratio <= 0.72:
        score += 0.2
        reasons.append("black_concrete_present")
    if 0.06 <= white_ratio <= 0.82:
        score += 0.2
        reasons.append("white_concrete_present")
    if floor_like_ratio >= 0.28:
        score += 0.1
        reasons.append("large_floor_area")
    if black_ratio >= 0.1 and white_ratio >= 0.1:
        score += 0.15
        reasons.append("black_white_layering")
    if grid_line_count >= 8:
        score += 0.15
        reasons.append("repeated_grid_lines")
    if grid_line_count >= 16:
        score += 0.1
        reasons.append("strong_grid_pattern")
    if float(saturation.mean() / 255.0) <= 0.38:
        score += 0.05
        reasons.append("low_saturation_floor")

    # Require both concrete tones and repeated long edges. A purely black or
    # purely white industrial area must not pass as the private-dimension floor.
    has_both_tones = black_ratio >= 0.06 and white_ratio >= 0.06
    if not has_both_tones:
        score -= 0.25
        reasons.append("missing_concrete_tone")

    score = round(float(np.clip(score, 0.0, 1.0)), 4)
    return PrivateDimensionAssessment(
        is_private_dimension=score >= 0.78,
        is_uncertain=0.5 <= score < 0.78,
        score=score,
        black_ratio=round(black_ratio, 6),
        white_ratio=round(white_ratio, 6),
        floor_like_ratio=round(floor_like_ratio, 6),
        grid_line_count=grid_line_count,
        reasons=tuple(reasons),
    )

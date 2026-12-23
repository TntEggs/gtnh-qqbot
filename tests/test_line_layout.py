from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from PIL import Image, ImageDraw

from src.perception.line_layout import analyze_line_layout


def _canvas(width: int = 1200, height: int = 700) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width, height), (30, 32, 36))
    return image, ImageDraw.Draw(image)


def _block(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=8, fill=(45, 48, 54), outline=(150, 155, 165), width=3)


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    color = (215, 218, 224)
    draw.line((start, end), fill=color, width=5)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    draw.polygon(
        [
            end,
            (end[0] - 22 * math.cos(angle - 0.45), end[1] - 22 * math.sin(angle - 0.45)),
            (end[0] - 22 * math.cos(angle + 0.45), end[1] - 22 * math.sin(angle + 0.45)),
        ],
        fill=color,
    )


def test_clean_line_layout_has_no_issues(tmp_path: Path) -> None:
    image, draw = _canvas()
    _block(draw, (80, 260, 320, 420))
    _block(draw, (470, 260, 710, 420))
    _block(draw, (860, 260, 1100, 420))
    _arrow(draw, (330, 340), (460, 340))
    _arrow(draw, (720, 340), (850, 340))
    path = tmp_path / "clean.png"
    image.save(path)

    report = analyze_line_layout(path)

    assert report.status == "ok"
    assert len(report.blocks) == 3
    assert len(report.arrows) == 2
    assert report.issues == ()
    assert all(arrow.head_found for arrow in report.arrows)


def test_overlapping_blocks_are_reported(tmp_path: Path) -> None:
    image, draw = _canvas()
    _block(draw, (300, 200, 620, 450))
    _block(draw, (520, 260, 840, 480))
    path = tmp_path / "overlap.png"
    image.save(path)

    report = analyze_line_layout(path)

    assert len(report.blocks) == 2
    assert any(issue.kind == "overlap" for issue in report.issues)
    assert report.status == "issues"


def test_arrow_through_block_is_reported(tmp_path: Path) -> None:
    image, draw = _canvas()
    _block(draw, (80, 260, 280, 420))
    _block(draw, (480, 260, 680, 420))
    _block(draw, (880, 260, 1080, 420))
    _arrow(draw, (280, 340), (880, 340))
    path = tmp_path / "through.png"
    image.save(path)

    report = analyze_line_layout(path)

    assert len(report.blocks) == 3
    assert any(issue.kind == "arrow_through_block" for issue in report.issues)
    assert report.has_errors


def test_crossing_arrows_are_reported(tmp_path: Path) -> None:
    image, draw = _canvas()
    _block(draw, (80, 80, 260, 180))
    _block(draw, (900, 80, 1080, 180))
    _block(draw, (80, 520, 260, 620))
    _block(draw, (900, 520, 1080, 620))
    _arrow(draw, (270, 130), (890, 570))
    _arrow(draw, (270, 570), (890, 130))
    path = tmp_path / "cross.png"
    image.save(path)

    report = analyze_line_layout(path)

    assert len(report.arrows) == 2
    assert any(issue.kind == "arrow_crossing" for issue in report.issues)


def test_blank_image_returns_unknown(tmp_path: Path) -> None:
    image, _ = _canvas(800, 500)
    path = tmp_path / "blank.png"
    image.save(path)

    report = analyze_line_layout(path)

    assert report.status == "unknown"
    assert report.blocks == ()
    assert "未识别到" in report.summary[0]


def test_report_serialises_and_builds_prompt_block(tmp_path: Path) -> None:
    image, draw = _canvas()
    _block(draw, (300, 200, 620, 450))
    _block(draw, (520, 260, 840, 480))
    path = tmp_path / "overlap.png"
    image.save(path)

    report = analyze_line_layout(path)
    data = report.as_dict()
    prompt = report.to_prompt_block()

    assert data["status"] == "issues"
    assert isinstance(data["issues"], list)
    assert "产线截图识别" in prompt
    assert "重叠" in prompt

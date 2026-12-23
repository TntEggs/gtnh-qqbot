from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.perception.chat_screenshot import (
    ChatParseConfig,
    NullOcrEngine,
    parse_chat_screenshot,
)


def _chat_image(path: Path, *, empty: bool = False) -> Path:
    image = Image.new("RGB", (900, 600), (240, 240, 240))
    if not empty:
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((60, 60, 420, 160), radius=14, fill=(255, 255, 255))
        draw.rounded_rectangle((480, 210, 840, 320), radius=14, fill=(205, 232, 255))
        draw.rounded_rectangle((250, 380, 650, 440), radius=10, fill=(220, 220, 220))
        for y in (90, 115, 140):
            draw.line((80, y, 380, y), fill=(60, 60, 60), width=8)
        for y in (235, 265, 295):
            draw.line((500, y, 800, y), fill=(40, 40, 60), width=8)
        draw.line((280, 410, 620, 410), fill=(90, 90, 90), width=8)
    image.save(path)
    return path


class ScriptedOcr:
    """Fake OCR: returns text based on the vertical centre of the crop."""

    def __init__(self, mapping: dict[tuple[int, int], str]) -> None:
        self.mapping = mapping

    def read(self, image: Image.Image, region: tuple[int, int, int, int]) -> str:
        centre = (region[1] + region[3]) / 2
        for (top, bottom), text in self.mapping.items():
            if top <= centre <= bottom:
                return text
        return ""


def test_parses_bubbles_sides_and_metadata(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "chat.png")
    ocr = ScriptedOcr(
        {
            (0, 190): "12:30 @小明 高压蒸汽涡轮机怎么做",
            (190, 350): "先做高压锅炉，再上涡轮叶片",
            (350, 500): "群公告：周末维护",
        }
    )

    result = parse_chat_screenshot(path, ocr)

    assert result.status == "parsed"
    assert len(result.bubbles) == 3
    first, second, third = result.bubbles
    assert first.side == "left"
    assert second.side == "right"
    assert third.side == "center"
    assert first.timestamp == "12:30"
    assert first.mentions == ("小明",)
    assert "涡轮" in first.text
    assert "锅炉" in second.text


def test_prompt_block_is_grounded(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "chat.png")
    ocr = ScriptedOcr({(0, 500): "这条消息讲了配方"})

    prompt = parse_chat_screenshot(path, ocr).to_prompt_block()

    assert "群聊截图识别" in prompt
    assert "左侧/他人" in prompt
    assert "不要编造" in prompt


def test_without_ocr_reports_layout_only(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "chat.png")

    result = parse_chat_screenshot(path, NullOcrEngine())

    assert result.status == "layout_only"
    assert len(result.bubbles) == 3
    assert all(not bubble.readable for bubble in result.bubbles)
    prompt = result.to_prompt_block()
    assert "没有可用的 OCR" in prompt
    assert "不要猜测" in prompt


def test_blank_image_is_empty(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "blank.png", empty=True)

    result = parse_chat_screenshot(path)

    assert result.status == "empty"
    assert result.bubbles == ()


def test_plain_callable_ocr_is_supported(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "chat.png")

    result = parse_chat_screenshot(path, lambda image, box: "可调用 OCR")

    assert result.status == "parsed"
    assert all(bubble.text == "可调用 OCR" for bubble in result.bubbles)


def test_downscaled_input_keeps_original_coordinates(tmp_path: Path) -> None:
    path = _chat_image(tmp_path / "wide.png")
    # Re-render at a width above the parser's default limit.
    with Image.open(path) as opened:
        wide = opened.resize((1800, 1200))
    wide.save(path)

    result = parse_chat_screenshot(path, config=ChatParseConfig(max_width=900))

    assert result.width == 1800
    assert result.bubbles
    assert all(bubble.bbox[2] <= 1800 for bubble in result.bubbles)
    assert result.bubbles[0].bbox[0] >= 100  # left bubble starts near x=120

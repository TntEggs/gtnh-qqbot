"""Deterministic layout parsing for group-chat screenshots.

The parser does not "understand" the screenshot by itself.  It finds message
bubbles (text bands), decides whether each bubble sits on the left, right or
centre, runs a pluggable OCR engine on the bubble crop, and produces a compact
structured digest that the advisor model can safely use.

OCR is injected, never imported here: pass any object with ``read(image, box)``
or a plain ``callable``.  Tests use a scripted fake, so the default test suite
stays offline and model-free.

When no OCR is supplied the status is ``layout_only``; when nothing is found
it is ``empty``.  Both states are explicit and must not be turned into facts.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
from PIL import Image

__all__ = [
    "ChatBubble",
    "ChatParseConfig",
    "ChatScreenshot",
    "NullOcrEngine",
    "OcrEngine",
    "parse_chat_screenshot",
]


class OcrEngine(Protocol):
    def read(self, image: Image.Image, region: tuple[int, int, int, int]) -> str:
        ...


class NullOcrEngine:
    """Placeholder engine used when OCR is unavailable on the host."""

    def read(self, image: Image.Image, region: tuple[int, int, int, int]) -> str:
        return ""


@dataclass(frozen=True)
class ChatParseConfig:
    max_width: int = 1000
    background_threshold: float = 18.0
    row_ink_ratio: float = 0.008
    row_gap: int = 6
    min_band_height: int = 12
    system_width_ratio: float = 0.9


@dataclass(frozen=True)
class ChatBubble:
    index: int
    side: str  # "left" | "right" | "center"
    bbox: tuple[int, int, int, int]
    text: str
    timestamp: str
    mentions: tuple[str, ...]

    @property
    def readable(self) -> bool:
        return bool(self.text)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mentions"] = list(self.mentions)
        data["readable"] = self.readable
        return data


@dataclass(frozen=True)
class ChatScreenshot:
    status: str  # "parsed" | "layout_only" | "empty"
    width: int
    height: int
    bubbles: tuple[ChatBubble, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "width": self.width,
            "height": self.height,
            "bubbles": [bubble.as_dict() for bubble in self.bubbles],
        }

    def to_prompt_block(self) -> str:
        """Grounding block for the advisor prompt.  No invented content."""

        lines = ["【群聊截图识别】"]
        if self.status == "empty":
            lines.append("截图里没有识别到消息气泡，无法据此回答。")
            return "\n".join(lines)
        if self.status == "layout_only":
            lines.append(
                f"识别到 {len(self.bubbles)} 个消息气泡，但本机没有可用的 OCR，"
                "无法读取文字内容。"
            )
            lines.append("不要猜测截图内容，请让用户补充文字。")
            return "\n".join(lines)

        readable = [bubble for bubble in self.bubbles if bubble.readable]
        lines.append(f"识别到 {len(readable)} 条可读消息（本地 OCR，可能有误差）。")
        for bubble in readable:
            label = {
                "left": "左侧/他人",
                "right": "右侧/本人",
                "center": "居中/系统",
            }[bubble.side]
            timestamp = f" {bubble.timestamp}" if bubble.timestamp else ""
            lines.append(f"{bubble.index}. [{label}{timestamp}] {bubble.text}")
        missing = len(self.bubbles) - len(readable)
        if missing:
            lines.append(f"另有 {missing} 个气泡文字未识别，不要推测其内容。")
        lines.append(
            "回答规则：只依据以上可见文字；缺失或看不清的内容不要编造；"
            "信息不足时明确说明需要用户补充。"
        )
        return "\n".join(lines)


_TIMESTAMP_RE = re.compile(r"^\s*(\d{1,2}:\d{2})\s*")
_MENTION_RE = re.compile(r"@([\w\u4e00-\u9fff\-_]{1,24})")


def _load(source: str | Path | Image.Image, cfg: ChatParseConfig) -> tuple[np.ndarray, float]:
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    original_width = image.width
    if image.width > cfg.max_width:
        ratio = cfg.max_width / image.width
        image = image.resize(
            (cfg.max_width, max(1, round(image.height * ratio))),
            Image.Resampling.BILINEAR,
        )
    return np.asarray(image, dtype=np.float32), original_width / image.width


def _background_color(rgb: np.ndarray) -> np.ndarray:
    height, width, _ = rgb.shape
    strip = max(1, min(height, width) // 40)
    border = np.concatenate(
        [
            rgb[:strip].reshape(-1, 3),
            rgb[-strip:].reshape(-1, 3),
            rgb[:, :strip].reshape(-1, 3),
            rgb[:, -strip:].reshape(-1, 3),
        ]
    )
    quantized = (border // 8).astype(np.int32)
    packed = quantized[:, 0] * 1024 + quantized[:, 1] * 32 + quantized[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    chosen = values[int(np.argmax(counts))]
    r = (chosen // 1024) * 8 + 4
    g = ((chosen // 32) % 32) * 8 + 4
    b = (chosen % 32) * 8 + 4
    return np.array([r, g, b], dtype=np.float32)


def _bands(mask: np.ndarray, cfg: ChatParseConfig) -> list[tuple[int, int]]:
    height, width = mask.shape
    ratio = mask.sum(axis=1) / max(1, width)
    active = np.flatnonzero(ratio >= cfg.row_ink_ratio)
    if active.size == 0:
        return []
    bands: list[tuple[int, int]] = []
    start = int(active[0])
    last = int(active[0])
    for row in active[1:]:
        row = int(row)
        if row - last > cfg.row_gap:
            if last - start + 1 >= cfg.min_band_height:
                bands.append((start, last))
            start = row
        last = row
    if last - start + 1 >= cfg.min_band_height:
        bands.append((start, last))
    return bands


def _band_box(mask: np.ndarray, start: int, end: int) -> tuple[int, int, int, int] | None:
    columns = np.flatnonzero(mask[start : end + 1].sum(axis=0))
    if columns.size == 0:
        return None
    return (int(columns[0]), start, int(columns[-1]) + 1, end + 1)


def _read_text(
    ocr: OcrEngine | Callable[[Image.Image, tuple[int, int, int, int]], str] | None,
    image: Image.Image,
    box: tuple[int, int, int, int],
) -> str:
    if ocr is None:
        return ""
    if hasattr(ocr, "read"):
        text = ocr.read(image, box)  # type: ignore[union-attr]
    else:
        text = ocr(image, box)
    return " ".join(str(text or "").split())


def _side(box: tuple[int, int, int, int], width: int, cfg: ChatParseConfig) -> str:
    box_width = box[2] - box[0]
    if box_width >= width * cfg.system_width_ratio:
        return "center"
    center = (box[0] + box[2]) / 2
    if center < width / 2 - width * 0.03:
        return "left"
    if center > width / 2 + width * 0.03:
        return "right"
    return "center"


def parse_chat_screenshot(
    source: str | Path | Image.Image,
    ocr: OcrEngine | Callable[[Image.Image, tuple[int, int, int, int]], str] | None = None,
    config: ChatParseConfig | None = None,
) -> ChatScreenshot:
    """Find chat bubbles and OCR them into a structured, grounded digest."""

    cfg = config or ChatParseConfig()
    rgb, inverse_scale = _load(source, cfg)
    height, width = rgb.shape[:2]
    background = _background_color(rgb)
    distance = np.linalg.norm(rgb - background, axis=2)
    mask = distance > cfg.background_threshold

    bands = _bands(mask, cfg)
    if not bands:
        return ChatScreenshot(
            status="empty",
            width=round(width * inverse_scale),
            height=round(height * inverse_scale),
            bubbles=(),
        )

    full = Image.fromarray(rgb.astype(np.uint8))
    bubbles: list[ChatBubble] = []
    for index, (start, end) in enumerate(bands, start=1):
        box = _band_box(mask, start, end)
        if box is None:
            continue
        text = _read_text(ocr, full, box)
        timestamp = ""
        match = _TIMESTAMP_RE.match(text)
        if match:
            timestamp = match.group(1)
            text = text[match.end() :].strip()
        mentions = tuple(dict.fromkeys(_MENTION_RE.findall(text)))
        scaled_box = (
            round(box[0] * inverse_scale),
            round(box[1] * inverse_scale),
            round(box[2] * inverse_scale),
            round(box[3] * inverse_scale),
        )
        bubbles.append(
            ChatBubble(
                index=index,
                side=_side(box, width, cfg),
                bbox=scaled_box,
                text=text,
                timestamp=timestamp,
                mentions=mentions,
            )
        )

    if not bubbles:
        status = "empty"
    elif any(bubble.readable for bubble in bubbles):
        status = "parsed"
    else:
        status = "layout_only"
    return ChatScreenshot(
        status=status,
        width=round(width * inverse_scale),
        height=round(height * inverse_scale),
        bubbles=tuple(bubbles),
    )

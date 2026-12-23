"""Deterministic Pillow card rendering for the GTNH bot.

Every pixel is produced by plain Pillow drawing calls.  There is no model,
no GPU, no network and no clock involved, so identical input always yields
identical bytes.

Only ``Pillow`` is required (already listed in ``requirements-image.txt``).
Nothing else in ``src.tools`` imports this module, so environments without
Pillow keep working.

Fonts are resolved at runtime with cross-platform candidates and can be
overridden for the deployment host:

    GTNH_RENDER_FONT       regular font file
    GTNH_RENDER_FONT_BOLD  bold font file
    GTNH_RENDER_FONT_MONO  monospace font file

Run ``python -m src.tools.image_render --check`` on the target machine to
verify that a CJK font was found.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.base_advisor.recipe_service import RecipeLookup

__all__ = [
    "ItemStack",
    "RecipeCard",
    "card_from_lookup",
    "font_report",
    "render_recipe_card",
    "render_status_card",
]


class _Palette:
    bg = "#14161a"
    grid = "#191c21"
    panel = "#1f232b"
    panel_alt = "#232a35"
    border = "#2f3644"
    border_soft = "#3a4557"
    text = "#e6e9ef"
    muted = "#8b93a3"
    faint = "#5d6675"
    accent = "#5aa9e6"
    gold = "#d6a44a"
    green = "#6fcf97"
    red = "#e06c75"


_VALID_STATUS = {"matched", "missing", "ambiguous", "unknown"}

_MARGIN = 28
_WIDTH = 920
_ITEM_H = 84
_ITEM_GAP = 16
_ITEM_W = 240


@dataclass(frozen=True)
class ItemStack:
    """One input/output line on a recipe card."""

    name: str
    amount: str = ""
    note: str = ""


@dataclass(frozen=True)
class RecipeCard:
    """Everything needed to draw a card.  No implicit state, no clock."""

    title: str
    subtitle: str = ""
    tier: str = ""
    machine: str = ""
    inputs: tuple[ItemStack, ...] = ()
    outputs: tuple[ItemStack, ...] = ()
    stats: tuple[tuple[str, str], ...] = ()
    source: str = ""
    footer: str = ""
    status: str = "matched"

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUS:
            raise ValueError(
                f"status must be one of {sorted(_VALID_STATUS)}, got {self.status!r}"
            )


# ---------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------

_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "regular": (
        os.environ.get("GTNH_RENDER_FONT", ""),
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ),
    "bold": (
        os.environ.get("GTNH_RENDER_FONT_BOLD", ""),
        r"C:\Windows\Fonts\msyhbd.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ),
    "mono": (
        os.environ.get("GTNH_RENDER_FONT_MONO", ""),
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ),
}


@lru_cache(maxsize=8)
def resolve_font_path(kind: str) -> Path | None:
    """Return the first usable font file for ``kind`` on this host."""

    candidates = list(_FONT_CANDIDATES.get(kind, ()))
    # Bold falls back to regular when no dedicated bold face is installed.
    if kind in {"bold", "mono"}:
        candidates.extend(_FONT_CANDIDATES["regular"])
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path
        except OSError:  # pragma: no cover - unreadable file
            continue
    return None


def font_report() -> dict[str, str | None]:
    """Return the resolved font path per role (``None`` when missing)."""

    return {
        kind: (str(path) if (path := resolve_font_path(kind)) else None)
        for kind in ("regular", "bold", "mono")
    }


@lru_cache(maxsize=64)
def _font(kind: str, size: int) -> ImageFont.ImageFont:
    path = resolve_font_path(kind)
    if path is not None:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:  # pragma: no cover - corrupt font
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./+\-]+|\s+|.", re.DOTALL)


def _width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    return draw.textlength(text, font=font)


def _truncate(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> str:
    if not text or _width(draw, text, font) <= max_width:
        return text
    ellipsis = "…"
    budget = max_width - _width(draw, ellipsis, font)
    if budget <= 0:
        return ellipsis
    kept = ""
    for char in text:
        if _width(draw, kept + char, font) > budget:
            break
        kept += char
    return kept.rstrip() + ellipsis


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    """Greedy wrap that keeps ASCII words intact and breaks CJK per char."""

    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        current = ""
        for token in _TOKEN_RE.findall(paragraph):
            if token.isspace():
                if current:
                    current += " "
                continue
            candidate = current + token
            if current and _width(draw, candidate, font) > max_width:
                lines.append(current.rstrip())
                current = token
            else:
                current = candidate
        if current.strip():
            lines.append(current.rstrip())
    if not lines:
        return [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and _width(draw, lines[-1] + "…", font) > max_width:
            lines[-1] = lines[-1][:-1]
        lines[-1] = lines[-1].rstrip() + "…"
    return lines


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: str,
) -> None:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(
        (cx - (right + left) / 2, cy - (bottom + top) / 2),
        text,
        font=font,
        fill=fill,
    )


def _draw_right(
    draw: ImageDraw.ImageDraw,
    right: int,
    top: int,
    text: str,
    font: ImageFont.ImageFont,
    fill: str,
) -> None:
    draw.text((right - _width(draw, text, font), top), text, font=font, fill=fill)


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def _panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int = 12,
    fill: str = _Palette.panel,
    outline: str = _Palette.border,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    elbow_x: int,
    end: tuple[int, int],
    *,
    color: str = _Palette.border_soft,
) -> None:
    """Horizontal -> vertical -> horizontal elbow arrow."""

    sx, sy = start
    ex, ey = end
    draw.line((sx, sy, elbow_x, sy), fill=color, width=2)
    draw.line((elbow_x, sy, elbow_x, ey), fill=color, width=2)
    draw.line((elbow_x, ey, ex, ey), fill=color, width=2)
    if ex >= elbow_x:
        draw.polygon([(ex + 8, ey), (ex - 2, ey - 5), (ex - 2, ey + 5)], fill=color)
    else:
        draw.polygon([(ex - 8, ey), (ex + 2, ey - 5), (ex + 2, ey + 5)], fill=color)


def _background(size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, _Palette.bg)
    draw = ImageDraw.Draw(image)
    for x in range(0, size[0], 40):
        draw.line((x, 0, x, size[1]), fill=_Palette.grid)
    for y in range(0, size[1], 40):
        draw.line((0, y, size[0], y), fill=_Palette.grid)
    return image


def _status_color(status: str) -> str:
    return {
        "matched": _Palette.green,
        "missing": _Palette.red,
        "ambiguous": _Palette.gold,
        "unknown": _Palette.muted,
    }[status]


# ---------------------------------------------------------------------------
# card parts
# ---------------------------------------------------------------------------


def _draw_header(draw: ImageDraw.ImageDraw, card: RecipeCard, width: int) -> None:
    _panel(draw, (_MARGIN, 24, width - _MARGIN, 112), radius=14)
    icon = (_MARGIN + 16, 40, _MARGIN + 64, 88)
    draw.rounded_rectangle(
        icon, radius=10, fill=_Palette.panel_alt, outline=_Palette.accent, width=2
    )
    _draw_centered(
        draw, (icon[0] + icon[2]) / 2, (icon[1] + icon[3]) / 2, "GT",
        _font("bold", 22), _Palette.accent,
    )

    title_x = _MARGIN + 84
    tier_w = 0
    if card.tier:
        tier_w = 76
        draw.rounded_rectangle(
            (width - _MARGIN - 16 - tier_w, 46, width - _MARGIN - 16, 82),
            radius=8,
            fill="#2a2318",
            outline=_Palette.gold,
            width=2,
        )
        _draw_centered(
            draw,
            width - _MARGIN - 16 - tier_w / 2,
            64,
            card.tier,
            _font("bold", 20),
            _Palette.gold,
        )
    title_max = width - _MARGIN - 24 - title_x - tier_w
    draw.text(
        (title_x, 42),
        _truncate(draw, card.title, _font("bold", 30), title_max),
        font=_font("bold", 30),
        fill=_Palette.text,
    )
    if card.subtitle:
        draw.text(
            (title_x, 79),
            _truncate(draw, card.subtitle, _font("regular", 15), title_max),
            font=_font("regular", 15),
            fill=_Palette.muted,
        )


def _render_item(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    item: ItemStack,
    accent: str,
) -> None:
    _panel(draw, (x, y, x + _ITEM_W, y + _ITEM_H))
    icon = (x + 14, y + 18, x + 62, y + 66)
    draw.rounded_rectangle(
        icon, radius=8, fill=_Palette.panel_alt, outline=accent, width=1
    )
    glyph = (item.name or "?").strip()[:1] or "?"
    _draw_centered(
        draw, (icon[0] + icon[2]) / 2, (icon[1] + icon[3]) / 2,
        glyph, _font("bold", 22), accent,
    )

    text_x = x + 76
    max_w = _ITEM_W - 90
    draw.text(
        (text_x, y + 16),
        _truncate(draw, item.name, _font("regular", 19), max_w),
        font=_font("regular", 19),
        fill=_Palette.text,
    )
    draw.text(
        (text_x, y + 44),
        _truncate(draw, item.amount, _font("mono", 16), max_w),
        font=_font("mono", 16),
        fill=_Palette.green,
    )
    if item.note:
        draw.text(
            (text_x, y + 63),
            _truncate(draw, item.note, _font("regular", 12), max_w),
            font=_font("regular", 12),
            fill=_Palette.muted,
        )


def _draw_machine(
    draw: ImageDraw.ImageDraw,
    card: RecipeCard,
    x: int,
    top: int,
    height: int,
) -> None:
    width = 280
    _panel(
        draw, (x, top, x + width, top + height), radius=16,
        fill=_Palette.panel, outline=_Palette.accent, width=3,
    )
    _draw_centered(
        draw, x + width / 2, top + 28, "多方块 / 机器",
        _font("regular", 13), _Palette.muted,
    )
    lines = _wrap(draw, card.machine or "未指定机器", _font("bold", 22), 220, 2)
    line_y = top + height / 2 - (len(lines) - 1) * 14
    for line in lines:
        _draw_centered(
            draw, x + width / 2, line_y, line, _font("bold", 22), _Palette.text
        )
        line_y += 28
    if not card.inputs and not card.outputs:
        _draw_centered(
            draw, x + width / 2, top + height - 26, "无输入/输出数据",
            _font("regular", 12), _Palette.muted,
        )


def _layout_stats(
    draw: ImageDraw.ImageDraw,
    stats: Sequence[tuple[str, str]],
    width: int,
    top: int,
) -> int:
    if not stats:
        return top - 22
    x = _MARGIN
    y = top
    row_h = 46
    max_chip = width - 2 * _MARGIN
    text_budget = max(40, (max_chip - 42) // 2)
    for label, value in stats:
        label = _truncate(draw, label, _font("regular", 13), text_budget)
        value = _truncate(draw, value, _font("bold", 18), text_budget)
        chip_w = min(
            int(_width(draw, label, _font("regular", 13)))
            + int(_width(draw, value, _font("bold", 18)))
            + 42,
            max_chip,
        )
        if x + chip_w > width - _MARGIN and x > _MARGIN:
            x = _MARGIN
            y += row_h + 10
        draw.rounded_rectangle(
            (x, y, x + chip_w, y + row_h), radius=10,
            fill=_Palette.panel, outline=_Palette.border, width=1,
        )
        draw.text((x + 14, y + 5), label, font=_font("regular", 13), fill=_Palette.muted)
        draw.text((x + 14, y + 21), value, font=_font("bold", 18), fill=_Palette.gold)
        x += chip_w + 10
    return y + row_h


def _draw_footer(
    draw: ImageDraw.ImageDraw,
    card: RecipeCard,
    width: int,
    top: int,
) -> None:
    draw.line((_MARGIN, top, width - _MARGIN, top), fill=_Palette.border, width=1)
    limit = width - 2 * _MARGIN - 120
    draw.text(
        (_MARGIN + 16, top + 14),
        _truncate(draw, card.footer or "确定性渲染 · 无模型参与", _font("regular", 14), limit),
        font=_font("regular", 14),
        fill=_Palette.muted,
    )
    if card.source:
        draw.text(
            (_MARGIN + 16, top + 36),
            _truncate(draw, f"来源：{card.source}", _font("regular", 12), limit),
            font=_font("regular", 12),
            fill=_Palette.faint,
        )
    _draw_right(
        draw, width - _MARGIN - 16, top + 14, "GTNH",
        _font("bold", 13), _Palette.border_soft,
    )


# ---------------------------------------------------------------------------
# public renderers
# ---------------------------------------------------------------------------


def render_recipe_card(
    card: RecipeCard,
    path: str | Path,
    *,
    width: int = _WIDTH,
) -> Path:
    """Draw ``card`` as PNG and return the resolved output path."""

    if card.status != "matched":
        return render_status_card(card, path, width=width)

    rows = max(len(card.inputs), len(card.outputs), 1)
    stack_h = rows * _ITEM_H + (rows - 1) * _ITEM_GAP
    content_top = 170
    machine_h = max(160, min(220, stack_h))
    stats_top = content_top + stack_h + 30
    stats_bottom = stats_top + (46 if card.stats else 0)
    footer_top = stats_bottom + 22
    height = footer_top + 64 + 22

    image = _background((width, height))
    draw = ImageDraw.Draw(image)
    _draw_header(draw, card, width)

    if card.inputs:
        draw.text((_MARGIN, 134), "输入", font=_font("bold", 17), fill=_Palette.muted)
    if card.outputs:
        draw.text(
            (width - _MARGIN - _ITEM_W, 134), "输出",
            font=_font("bold", 17), fill=_Palette.muted,
        )

    machine_x = (width - 280) // 2
    machine_cy = content_top + stack_h // 2
    machine_top = machine_cy - machine_h // 2

    left_end = _MARGIN + _ITEM_W
    right_start = width - _MARGIN - _ITEM_W
    for index, item in enumerate(card.inputs):
        y = content_top + index * (_ITEM_H + _ITEM_GAP)
        _render_item(draw, _MARGIN, y, item, _Palette.accent)
        _arrow(
            draw,
            (left_end, y + _ITEM_H // 2),
            machine_x - 26 - index * 5,
            (machine_x - 10, machine_cy),
        )
    for index, item in enumerate(card.outputs):
        y = content_top + index * (_ITEM_H + _ITEM_GAP)
        _render_item(draw, right_start, y, item, _Palette.green)
        _arrow(
            draw,
            (machine_x + 280, machine_cy),
            machine_x + 306 + index * 5,
            (right_start - 8, y + _ITEM_H // 2),
        )

    _draw_machine(draw, card, machine_x, machine_top, machine_h)
    _layout_stats(draw, card.stats, width, stats_top)
    _draw_footer(draw, card, width, footer_top)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG")
    return out.resolve()


def render_status_card(
    card: RecipeCard,
    path: str | Path,
    *,
    width: int = _WIDTH,
) -> Path:
    """Draw an explicit missing/ambiguous card without fabricating data."""

    label = {
        "missing": "未找到匹配条目",
        "ambiguous": "需要更具体的名称",
        "unknown": "无法确认",
        "matched": "已匹配",
    }[card.status]
    color = _status_color(card.status)
    height = 416

    image = _background((width, height))
    draw = ImageDraw.Draw(image)

    _panel(draw, (_MARGIN, 24, width - _MARGIN, 112), radius=14)
    icon = (_MARGIN + 16, 40, _MARGIN + 64, 88)
    draw.rounded_rectangle(
        icon, radius=10, fill=_Palette.panel_alt, outline=color, width=2
    )
    _draw_centered(
        draw, (icon[0] + icon[2]) / 2, (icon[1] + icon[3]) / 2, "?",
        _font("bold", 24), color,
    )
    draw.text(
        (_MARGIN + 84, 42),
        _truncate(draw, card.title or "查询", _font("bold", 28), width - 2 * _MARGIN - 120),
        font=_font("bold", 28),
        fill=_Palette.text,
    )
    draw.text((_MARGIN + 84, 80), label, font=_font("regular", 15), fill=color)

    _panel(draw, (_MARGIN, 140, width - _MARGIN, 310), radius=14)
    message = card.subtitle or "本地知识中没有找到对应记录，请补充更精确的名称。"
    lines = _wrap(draw, message, _font("regular", 18), width - 2 * _MARGIN - 48, 4)
    y = 172
    for line in lines:
        draw.text((_MARGIN + 24, y), line, font=_font("regular", 18), fill=_Palette.text)
        y += 30
    draw.text(
        (_MARGIN + 24, 274),
        "未使用旧快照或推测数据",
        font=_font("regular", 13),
        fill=_Palette.muted,
    )

    _draw_footer(draw, card, width, 330)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG")
    return out.resolve()


def card_from_lookup(
    lookup: "RecipeLookup",
    *,
    subtitle_limit: int = 180,
) -> RecipeCard:
    """Adapt a ``RecipeLookup`` without importing the advisor at module load."""

    answer = " ".join(str(lookup.answer or "").split())
    if len(answer) > subtitle_limit:
        answer = answer[: subtitle_limit - 1].rstrip() + "…"
    return RecipeCard(
        title=str(lookup.title or lookup.query),
        subtitle=answer,
        source=" · ".join(str(item) for item in lookup.sources if item),
        status=lookup.status if lookup.status in _VALID_STATUS else "unknown",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _demo_card() -> RecipeCard:
    return RecipeCard(
        title="高压蒸汽涡轮机",
        subtitle="High Pressure Steam Turbine · 多方块结构",
        tier="HV",
        machine="蒸汽涡轮",
        inputs=(ItemStack("蒸汽", "1000 mB/t"), ItemStack("涡轮叶片", "x4")),
        outputs=(ItemStack("蒸馏水", "960 mB/t", "副产物"),),
        stats=(("输出功率", "2048 EU/t"), ("耗时", "20 t"), ("效率", "100%")),
        source="本地知识快照",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GTNH deterministic card renderer")
    parser.add_argument("--demo", metavar="PNG", help="render the built-in demo card")
    parser.add_argument("--check", action="store_true", help="print resolved fonts")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="render twice, verify bytes and report fonts (no pytest needed)",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return _selftest()

    if args.check:
        report = font_report()
        for kind, path in report.items():
            print(f"{kind:8} {path or 'NOT FOUND'}")
        if report["regular"] is None:
            print("警告：未找到中文字体，中文将显示为方块。")
            print("Debian/Ubuntu: apt install fonts-noto-cjk")
            return 1
        return 0

    if args.demo:
        out = render_recipe_card(_demo_card(), args.demo)
        print(out)
        return 0

    parser.print_help()
    return 2


def _selftest() -> int:
    """Host-independent smoke test: run this on the deployment machine."""

    failures = 0
    report = font_report()
    print("fonts:")
    for kind, path in report.items():
        print(f"  {kind:8} {path or 'NOT FOUND'}")
    if report["regular"] is None:
        failures += 1
        print("  -> 未找到中文字体，中文会显示为方块。")
        print("     Debian/Ubuntu: apt install fonts-noto-cjk")
        print("     或设置环境变量 GTNH_RENDER_FONT=/path/to/font.ttf")

    with tempfile.TemporaryDirectory(prefix="gtnh-render-") as tmp:
        first = render_recipe_card(_demo_card(), Path(tmp) / "a.png")
        second = render_recipe_card(_demo_card(), Path(tmp) / "b.png")
        digest_a = hashlib.sha256(first.read_bytes()).hexdigest()
        digest_b = hashlib.sha256(second.read_bytes()).hexdigest()
        with Image.open(first) as image:
            size = image.size
            mode = image.mode

        print(f"size: {size[0]}x{size[1]}  mode: {mode}")
        print(f"sha256: {digest_a}")
        if digest_a != digest_b:
            failures += 1
            print("FAIL: 两次渲染字节不一致")
        if size[0] != _WIDTH or size[1] <= 400:
            failures += 1
            print(f"FAIL: 输出尺寸异常 {size}")
        if mode != "RGB":
            failures += 1
            print(f"FAIL: 色彩模式异常 {mode}")
        if first.stat().st_size < 5_000:
            failures += 1
            print("FAIL: 输出文件过小，可能是空白图")

    if failures:
        print(f"selftest FAILED ({failures} 项)")
        return 1
    print("selftest OK")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

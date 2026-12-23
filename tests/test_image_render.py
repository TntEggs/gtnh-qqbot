from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.base_advisor.recipe_service import RecipeLookup
from src.tools.image_render import (
    ItemStack,
    RecipeCard,
    card_from_lookup,
    render_recipe_card,
    render_status_card,
)


def _card(**overrides) -> RecipeCard:
    data = dict(
        title="高压蒸汽涡轮机",
        subtitle="High Pressure Steam Turbine",
        tier="HV",
        machine="蒸汽涡轮",
        inputs=(ItemStack("蒸汽", "1000 mB/t"), ItemStack("涡轮叶片", "x4")),
        outputs=(ItemStack("蒸馏水", "960 mB/t", "副产物"),),
        stats=(("输出功率", "2048 EU/t"), ("耗时", "20 t")),
        source="本地知识快照",
    )
    data.update(overrides)
    return RecipeCard(**data)


def test_render_recipe_card_writes_png(tmp_path: Path) -> None:
    out = render_recipe_card(_card(), tmp_path / "card.png")

    assert out.is_file()
    assert out == (tmp_path / "card.png").resolve()
    with Image.open(out) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size[0] == 920
        assert image.size[1] > 400


def test_render_is_byte_deterministic(tmp_path: Path) -> None:
    first = render_recipe_card(_card(), tmp_path / "a.png")
    second = render_recipe_card(_card(), tmp_path / "b.png")

    assert first.read_bytes() == second.read_bytes()


def test_render_uses_all_inputs_and_outputs_rows(tmp_path: Path) -> None:
    one_row = render_recipe_card(
        _card(inputs=(), outputs=()), tmp_path / "empty.png"
    )
    many = _card(
        inputs=tuple(ItemStack(f"材料{i}", f"x{i + 1}") for i in range(4)),
        outputs=tuple(ItemStack(f"产物{i}", f"x{i + 1}") for i in range(3)),
    )
    tall = render_recipe_card(many, tmp_path / "many.png")

    with Image.open(one_row) as image:
        short_h = image.size[1]
    with Image.open(tall) as image:
        tall_h = image.size[1]
    assert tall_h > short_h


def test_long_text_is_truncated_not_overflowed(tmp_path: Path) -> None:
    card = _card(
        title="非常长的标题" * 20,
        subtitle="很长的副标题" * 40,
        machine="非常长的机器名称" * 10,
        source="source/" + "x" * 500,
        stats=(("很长的统计标签" * 10, "1234567890"),),
    )
    out = render_recipe_card(card, tmp_path / "long.png")

    with Image.open(out) as image:
        assert image.size[0] == 920
        assert image.size[1] > 400


@pytest.mark.parametrize("status", ["missing", "ambiguous", "unknown"])
def test_non_matched_status_renders_status_card(tmp_path: Path, status: str) -> None:
    card = RecipeCard(title="不存在的机器", subtitle="", status=status)
    out = render_recipe_card(card, tmp_path / f"{status}.png")

    with Image.open(out) as image:
        assert image.size == (920, 416)
    # The status path must not require recipe fields.
    assert render_status_card(card, tmp_path / f"{status}-direct.png").is_file()


def test_invalid_status_is_rejected() -> None:
    with pytest.raises(ValueError):
        RecipeCard(title="x", status="made-up")


def test_card_from_lookup_preserves_status_and_sources() -> None:
    lookup = RecipeLookup(
        query="高压蒸汽涡轮机",
        status="missing",
        title="",
        answer="",
        sources=("knowledge/gtnh_quick_facts.json",),
        confidence="unknown",
        structured={},
    )
    card = card_from_lookup(lookup)

    assert card.title == "高压蒸汽涡轮机"
    assert card.status == "missing"
    assert "gtnh_quick_facts.json" in card.source


def test_module_has_no_model_dependencies() -> None:
    source = Path("src/tools/image_render.py").read_text(encoding="utf-8")
    for forbidden in ("import torch", "diffusers", "transformers", "janus"):
        assert forbidden not in source


def test_missing_cjk_font_falls_back_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tools import image_render

    monkeypatch.setattr(
        image_render,
        "_FONT_CANDIDATES",
        {"regular": (), "bold": (), "mono": ()},
    )
    image_render.resolve_font_path.cache_clear()
    image_render._font.cache_clear()
    try:
        out = image_render.render_recipe_card(
            image_render.RecipeCard(title="无字体环境", machine="测试"),
            tmp_path / "no-font.png",
        )
        assert out.is_file()
    finally:
        image_render.resolve_font_path.cache_clear()
        image_render._font.cache_clear()

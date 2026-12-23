from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.perception.image_review_queue import (
    append_unique,
    confirm_pending_image,
    finalize_remaining_as_negative,
    load_queue,
    review_folders,
    stage_pending_images,
    sync_confirmed_items,
)
from src.perception.private_dimension_detector import assess_private_dimension
from src.perception.qq_image_cache import (
    QQImageCacheIndex,
    extract_image_references,
)
from src.perception.screenshot_detector import assess_screenshot


def make_image(path: Path, size: tuple[int, int] = (800, 600)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for y in range(30, size[1], 40):
        draw.rectangle((20, y, size[0] - 20, y + 8), fill=(40, 60, 90))
    draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(20, 20, 20))
    image.save(path)


def test_extract_image_references_deduplicates_tokens() -> None:
    records = [
        {
            "id": "1",
            "time": "2026-10-01 12:00:00",
            "text": "[image] AABBCCDDEEFF0011.png [text] [image] AABBCCDDEEFF0011.png",
            "label": "gtnh_server_issue",
            "confidence": "high",
        }
    ]
    references = extract_image_references(records, group_id="123")
    assert len(references) == 1
    assert references[0].image_hash == "aabbccddeeff0011"
    assert references[0].extension == ".png"


def test_cache_prefers_original_over_thumbnail(tmp_path: Path) -> None:
    image_hash = "aabbccddeeff0011"
    make_image(tmp_path / "Pic" / "2026-10" / "Ori" / f"{image_hash}.png")
    make_image(tmp_path / "Pic" / "2026-10" / "Thumb" / f"{image_hash}_720.png")
    record = {
        "id": "1",
        "time": "2026-10-01 12:00:00",
        "text": f"[image] {image_hash}.png",
        "label": "daily_chat",
        "confidence": "medium",
    }
    reference = extract_image_references([record], group_id="123")[0]
    path = QQImageCacheIndex([tmp_path]).resolve(reference)
    assert path is not None
    assert path.parent.name == "Ori"


def test_screenshot_heuristic_detects_text_ui(tmp_path: Path) -> None:
    path = tmp_path / "screenshot.png"
    make_image(path)
    assessment = assess_screenshot(path)
    assert assessment.is_screenshot
    assert assessment.width == 800


def test_pending_queue_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "pending.jsonl"
    item = {"message_id": "1", "image_hash": "abc", "status": "pending"}
    assert append_unique(path, [item, dict(item)]) == 1
    assert append_unique(path, [dict(item)]) == 0
    assert load_queue(path) == [item]


def test_pending_image_moves_to_confirmed_folder(tmp_path: Path) -> None:
    folders = review_folders(tmp_path / "review")
    source = tmp_path / "source.png"
    make_image(source)
    item = {
        "message_id": "123",
        "image_hash": "aabbccdd",
        "status": "pending",
        "source_path": str(source),
    }
    staged, missing = stage_pending_images([item], folders["unconfirmed"])
    assert (staged, missing) == (1, 0)
    staged_path = Path(item["staged_path"])
    assert staged_path.is_file()

    confirmed = confirm_pending_image(
        item,
        label="private_dimension",
        confirmed_dir=folders["confirmed"],
    )
    assert confirmed.is_file()
    assert confirmed.parent.name == "private_dimension"
    assert not staged_path.exists()
    assert item["status"] == "confirmed"


def test_manual_confirmed_files_and_remaining_negative_are_synced(
    tmp_path: Path,
) -> None:
    folders = review_folders(tmp_path / "review")
    server_file = folders["confirmed"] / "minecraft_other" / "1__aaa.png"
    make_image(server_file)
    remaining_file = folders["unconfirmed"] / "2__bbb.png"
    make_image(remaining_file)
    items = [
        {
            "message_id": "1",
            "image_hash": "aaa",
            "status": "pending",
            "source_path": str(server_file),
        },
        {
            "message_id": "2",
            "image_hash": "bbb",
            "status": "pending",
            "source_path": str(remaining_file),
            "staged_path": str(remaining_file),
        },
    ]

    synchronized, unmatched = sync_confirmed_items(items, folders["confirmed"])
    assert (synchronized, unmatched) == (1, 0)
    moved, unmatched_remaining = finalize_remaining_as_negative(
        items,
        unconfirmed_dir=folders["unconfirmed"],
        confirmed_dir=folders["confirmed"],
    )
    assert (moved, unmatched_remaining) == (1, 0)
    assert items[0]["review_label"] == "minecraft_other"
    assert items[1]["review_label"] == "not_minecraft"
    assert not remaining_file.exists()
    assert (
        folders["confirmed"] / "not_minecraft" / "2__bbb.png"
    ).is_file()


def test_private_dimension_floor_pattern_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "private_dimension.png"
    size = 512
    image = Image.new("RGB", (size, size), (235, 235, 230))
    draw = ImageDraw.Draw(image)
    pitch = size // 4
    road_width = size // 32
    for offset in range(0, size + 1, pitch):
        draw.rectangle(
            (offset, 0, min(offset + road_width, size), size),
            fill=(30, 30, 30),
        )
        draw.rectangle(
            (0, offset, size, min(offset + road_width, size)),
            fill=(30, 30, 30),
        )
    image.save(path)
    assessment = assess_private_dimension(path)
    assert assessment.is_private_dimension
    assert "black_white_layering" in assessment.reasons


def test_plain_photo_does_not_match_private_floor(tmp_path: Path) -> None:
    path = tmp_path / "photo.jpg"
    random = np.random.default_rng(42)
    pixels = random.integers(40, 210, size=(480, 640, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    assessment = assess_private_dimension(path)
    assert not assessment.is_private_dimension

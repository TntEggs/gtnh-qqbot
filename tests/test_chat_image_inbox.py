import io
import json

import numpy as np
from PIL import Image

from src.perception.chat_image_inbox import ChatImageInbox


def image_bytes(value: int) -> bytes:
    array = np.full((24, 24, 3), value, dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def test_inbox_alerts_once_at_thirty_images(tmp_path) -> None:
    notices = []
    inbox = ChatImageInbox(
        tmp_path / "inbox",
        batch_size=30,
        notifier=notices.append,
    )
    triggered = []
    for index in range(30):
        result = inbox.save_bytes(
            image_bytes(index),
            message_id=str(index),
            group_id="123",
            timestamp=f"2026-12-02T12:00:{index:02d}+08:00",
        )
        if result.review_batch is not None:
            triggered.append(result.review_batch)
    assert len(notices) == 1
    assert len(triggered) == 1
    assert triggered[0].image_count == 30
    assert inbox.status()["saved_images"] == 30
    assert inbox.status()["pending_in_current_batch"] == 0
    notice = json.loads(
        open(triggered[0].notification_path, encoding="utf-8").read()
    )
    assert notice["status"] == "pending_review"


def test_duplicate_image_does_not_count_toward_batch(tmp_path) -> None:
    inbox = ChatImageInbox(tmp_path / "inbox", batch_size=2)
    data = image_bytes(80)
    first = inbox.save_bytes(data, message_id="1", group_id="123")
    second = inbox.save_bytes(
        data,
        message_id="2",
        group_id="123",
    )
    assert first.saved is not None
    assert second.duplicate
    assert inbox.status()["saved_images"] == 1
    assert inbox.status()["pending_in_current_batch"] == 1


def test_onebot_local_image_segment_is_saved(tmp_path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(image_bytes(120))
    inbox = ChatImageInbox(tmp_path / "inbox", batch_size=30)
    results = inbox.save_onebot_segments(
        [{"type": "image", "data": {"path": str(source)}}],
        message_id="100",
        group_id="123",
    )
    assert len(results) == 1
    assert results[0].saved is not None

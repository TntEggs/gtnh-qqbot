import json

from src.perception.chat_message_inbox import ChatConversationInbox


def test_message_inbox_alerts_at_thirty_messages(tmp_path) -> None:
    notices = []
    inbox = ChatConversationInbox(
        tmp_path / "messages",
        batch_size=30,
        notifier=notices.append,
    )
    trigger = None
    for index in range(30):
        result = inbox.save_text(
            f"第 {index} 条群聊消息",
            message_id=str(index),
            group_id="123",
            sender_id="456",
        )
        if result.review_batch is not None:
            trigger = result.review_batch
    assert len(notices) == 1
    assert trigger is not None
    assert trigger.message_count == 30
    assert inbox.status()["saved_messages"] == 30
    assert inbox.status()["pending_in_current_batch"] == 0
    notice = json.loads(
        open(trigger.notification_path, encoding="utf-8").read()
    )
    assert notice["status"] == "pending_review"


def test_duplicate_message_id_is_ignored(tmp_path) -> None:
    inbox = ChatConversationInbox(tmp_path / "messages", batch_size=30)
    first = inbox.save_text(
        "高炉怎么搭",
        message_id="100",
        group_id="123",
    )
    second = inbox.save_text(
        "高炉怎么搭",
        message_id="100",
        group_id="123",
    )
    assert first.saved is not None
    assert second.duplicate
    assert inbox.status()["saved_messages"] == 1


def test_onebot_message_combines_text_segments(tmp_path) -> None:
    inbox = ChatConversationInbox(tmp_path / "messages", batch_size=30)
    result = inbox.save_onebot_message(
        [
            {"type": "at", "data": {"qq": "123"}},
            {"type": "text", "data": {"text": "服务器又崩了"}},
            {"type": "image", "data": {"file": "test.png"}},
        ],
        message_id="200",
        group_id="123",
        sender_id="456",
    )
    assert result.saved is not None
    assert result.saved.text == "@ 服务器又崩了 [图片]"


def test_default_message_batch_size_is_500(tmp_path) -> None:
    inbox = ChatConversationInbox(tmp_path / "messages")
    assert inbox.status()["batch_size"] == 500

"""Gateway: the webhook secret, update parsing and deduplication."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.gateway import telegram as gateway
from app.gateway.updates import enqueue_once, extract_job, extract_task

SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"


class FakeQueue:
    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.jobs: list[tuple[str, tuple[Any, ...]]] = []

    async def set(self, name: str, value: Any, *, nx: bool, ex: int) -> bool | None:
        if nx and name in self.keys:
            return None
        self.keys.add(name)
        return True

    async def enqueue_job(self, function: str, *args: Any) -> None:
        self.jobs.append((function, args))


def update(update_id: int = 1, text: str = "Де useEffect?", **user: Any) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "message_id": 10,
            "chat": {"id": 1, "type": "private"},
            "from": {"id": 2, "is_bot": False, **user},
            "text": text,
            "date": 0,
        },
    }


@pytest.fixture
def queue(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeQueue]:
    monkeypatch.setattr(gateway.settings, "telegram_bot_secret", "right")
    q = FakeQueue()
    gateway.app.state.arq = q
    yield q
    del gateway.app.state.arq


def test_extract_task_from_text_message() -> None:
    assert extract_task(update()) == {
        "chat_id": 1,
        "message_id": 10,
        "user_id": 2,
        "conversation_id": "1:2",
        "text": "Де useEffect?",
        "thread_id": None,
    }


def test_extract_task_keeps_topic_thread() -> None:
    topic = update()
    topic["message"] |= {"message_thread_id": 77, "is_topic_message": True}
    task = extract_task(topic) or {}
    assert task["thread_id"] == 77
    assert task["conversation_id"] == "1:t77"  # each topic is its own conversation


def test_extract_task_drops_reply_thread_in_plain_group() -> None:
    # in a plain group message_thread_id is a reply chain, not a topic
    reply = update()
    reply["message"] |= {"message_thread_id": 5, "chat": {"id": 1, "type": "supergroup"}}
    assert (extract_task(reply) or {})["thread_id"] is None


def test_extract_task_ignores_non_text_and_bots() -> None:
    assert extract_task({"update_id": 1}) is None
    assert extract_task(update(text="")) is None
    assert extract_task(update(is_bot=True)) is None


async def test_same_update_is_enqueued_once() -> None:
    q = FakeQueue()
    task = extract_task(update())
    assert task is not None
    assert await enqueue_once(q, 1, "process_question", task)
    assert not await enqueue_once(q, 1, "process_question", task)
    assert q.jobs == [("process_question", (task,))]


def callback(data: str) -> dict[str, Any]:
    return {
        "update_id": 2,
        "callback_query": {
            "id": "cb1",
            "from": {"id": 2, "is_bot": False},
            "message": {"message_id": 55, "chat": {"id": 1, "type": "private"}},
            "data": data,
        },
    }


def test_feedback_click_becomes_feedback_job() -> None:
    assert extract_job(callback("fb:" + "a" * 32 + ":0")) == (
        "process_feedback",
        {
            "callback_id": "cb1",
            "chat_id": 1,
            "message_id": 55,
            "user_id": 2,
            "trace_id": "a" * 32,
            "positive": False,
        },
    )
    assert extract_job(callback("something-else")) is None
    no_chat = callback("fb:" + "a" * 32 + ":0")
    del no_chat["callback_query"]["message"]["chat"]
    assert extract_job(no_chat) is None
    assert extract_job(update()) == ("process_question", extract_task(update()))


def test_webhook_rejects_wrong_secret(queue: FakeQueue) -> None:
    r = TestClient(gateway.app).post(
        "/telegram/webhook", json=update(), headers={SECRET_HEADER: "wrong"}
    )
    assert r.status_code == 401
    assert queue.jobs == []


def test_webhook_closed_without_configured_secret(
    queue: FakeQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gateway.settings, "telegram_bot_secret", "")
    r = TestClient(gateway.app).post(
        "/telegram/webhook", json=update(), headers={SECRET_HEADER: ""}
    )
    assert r.status_code == 401


def test_webhook_enqueues_and_dedups_retries(queue: FakeQueue) -> None:
    client = TestClient(gateway.app)
    for _ in range(2):  # Telegram repeated the same update
        r = client.post("/telegram/webhook", json=update(), headers={SECRET_HEADER: "right"})
        assert r.status_code == 200
    assert len(queue.jobs) == 1


def test_webhook_rejects_body_that_is_not_json(queue: FakeQueue) -> None:
    r = TestClient(gateway.app).post(
        "/telegram/webhook", content=b"<html>", headers={SECRET_HEADER: "right"}
    )
    assert r.status_code == 400


def test_webhook_ignores_update_without_id(queue: FakeQueue) -> None:
    # 200, not 500: otherwise Telegram keeps retrying an update we can never handle
    body = update()
    del body["update_id"]
    r = TestClient(gateway.app).post(
        "/telegram/webhook", json=body, headers={SECRET_HEADER: "right"}
    )
    assert (r.status_code, r.json()) == (200, {"status": "ignored"})
    assert queue.jobs == []

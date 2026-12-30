"""Telegram update → job in the queue. Shared by the webhook and long polling."""

from collections.abc import Awaitable
from typing import Any, Protocol

from app.channels.telegram import parse_feedback

DEDUP_TTL_S = 24 * 3600


class Queue(Protocol):
    def set(self, name: str, value: int, *, nx: bool, ex: int) -> Awaitable[Any] | Any: ...

    async def enqueue_job(self, function: str, *args: Any) -> Any: ...


def extract_task(update: dict[str, Any]) -> dict[str, Any] | None:
    """Only text messages from people; the rest (photos, stickers, edits) is ignored."""
    msg = update.get("message")
    if not isinstance(msg, dict):
        return None
    text = msg.get("text")
    chat = msg.get("chat") or {}
    user = msg.get("from") or {}
    if not text or "id" not in chat or "id" not in user or user.get("is_bot"):
        return None
    # In a group without topics message_thread_id is a reply chain, not a topic: can't post there
    in_topic = msg.get("is_topic_message") or chat.get("type") == "private"
    thread_id = msg.get("message_thread_id") if in_topic else None
    return {
        "chat_id": chat["id"],
        "message_id": msg["message_id"],
        "user_id": user["id"],
        # Each topic is its own conversation; without topics, the user's conversation in this chat
        "conversation_id": f"{chat['id']}:t{thread_id}"
        if thread_id
        else f"{chat['id']}:{user['id']}",
        "text": text,
        "thread_id": thread_id,
    }


def extract_feedback(update: dict[str, Any]) -> dict[str, Any] | None:
    """A 👍/👎 click under an answer."""
    cb = update.get("callback_query")
    if not isinstance(cb, dict):
        return None
    parsed = parse_feedback(cb.get("data") or "")
    msg = cb.get("message") or {}
    chat = msg.get("chat") or {}
    if (
        parsed is None
        or "message_id" not in msg
        or "id" not in chat
        or "id" not in (cb.get("from") or {})
    ):
        return None
    trace_id, positive = parsed
    return {
        "callback_id": cb["id"],
        "chat_id": chat["id"],
        "message_id": msg["message_id"],
        "user_id": cb["from"]["id"],
        "trace_id": trace_id,
        "positive": positive,
    }


def extract_job(update: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Which worker job an update starts: a question, a score or none."""
    if task := extract_task(update):
        return "process_question", task
    if feedback := extract_feedback(update):
        return "process_feedback", feedback
    return None


async def enqueue_once(
    queue: Queue, update_id: int, function: str, payload: dict[str, Any]
) -> bool:
    # Telegram repeats an update until it gets 200: SET NX lets only the first one through
    if not await queue.set(f"tg:update:{update_id}", 1, nx=True, ex=DEDUP_TTL_S):
        return False
    await queue.enqueue_job(function, payload)
    return True

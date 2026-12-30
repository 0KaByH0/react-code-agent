"""Conversation memory: the last messages in Redis, so "and when was it written?" has context.

Only questions and final answers are stored, not tool output: answers already contain links
to files and commits, which gives the agent something to start the next question from.
"""

import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

from app.agent.llm import LLM

MAX_MESSAGES = 10  # the last 10 messages
TTL_S = 7 * 24 * 3600  # a conversation lives for 7 days after the last question
MAX_CHARS = 4000  # very long answers are cut: the key links are usually at the start


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    text: str


class ConversationMemory:
    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def load(self, conversation_id: str) -> list[Message]:
        raw = await self.redis.lrange(_key(conversation_id), 0, -1)
        return [Message(**json.loads(r)) for r in raw]

    async def append(self, conversation_id: str, question: str, answer: str) -> None:
        key = _key(conversation_id)
        pair = [Message("user", question[:MAX_CHARS]), Message("assistant", answer[:MAX_CHARS])]
        # One transaction: a crash between commands can't leave an untrimmed list without a TTL
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *(json.dumps(asdict(m), ensure_ascii=False) for m in pair))
            pipe.ltrim(key, -MAX_MESSAGES, -1)
            pipe.expire(key, TTL_S)
            await pipe.execute()

    async def reset(self, conversation_id: str) -> None:
        await self.redis.delete(_key(conversation_id))


def as_history(messages: list[Message], llm: LLM) -> list[Any]:
    return [
        llm.user_item(m.text) if m.role == "user" else llm.assistant_item(m.text) for m in messages
    ]


def _key(conversation_id: str) -> str:
    return f"conv:{conversation_id}"

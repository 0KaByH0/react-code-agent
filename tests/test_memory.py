"""Conversation memory: trimming to the last messages and the history format for the LLM."""

from app.agent import memory
from app.agent.memory import ConversationMemory, Message, as_history
from tests.test_loop import FakeLLM
from tests.test_worker import FakeRedis


async def test_keeps_only_last_messages_in_order() -> None:
    mem = ConversationMemory(FakeRedis())
    for i in range(7):
        await mem.append("c", f"q{i}", f"a{i}")
    messages = await mem.load("c")
    assert len(messages) == memory.MAX_MESSAGES
    assert messages[0] == Message("user", "q2")
    assert messages[-1] == Message("assistant", "a6")


async def test_long_answer_is_truncated() -> None:
    mem = ConversationMemory(FakeRedis())
    await mem.append("c", "q", "x" * (memory.MAX_CHARS + 500))
    assert len((await mem.load("c"))[1].text) == memory.MAX_CHARS


def test_history_uses_provider_items() -> None:
    items = as_history([Message("user", "q"), Message("assistant", "a")], FakeLLM([]))
    assert items == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

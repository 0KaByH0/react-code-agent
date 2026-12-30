"""Langfuse tracing with a fake client: no network."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
from langfuse import Langfuse

from app.agent.llm import LLMTurn
from app.config import Settings
from app.observability import (
    TracedLLM,
    make_langfuse,
    pseudonym,
    question_trace,
    traced_tools,
)
from app.tools.base import Tool, ToolError, schema
from tests.test_loop import FakeLLM, call


class FakeObservation:
    def __init__(self, start: dict[str, Any]) -> None:
        self.start = start
        self.updates: list[dict[str, Any]] = []

    def update(self, **kw: Any) -> None:
        self.updates.append(kw)


class FakeLangfuse:
    TRACE_ID = "a" * 32

    def __init__(self) -> None:
        self.observations: list[FakeObservation] = []
        self.scores: list[dict[str, Any]] = []

    @contextmanager
    def start_as_current_observation(self, **kw: Any) -> Iterator[FakeObservation]:
        obs = FakeObservation(kw)
        self.observations.append(obs)
        yield obs

    def get_current_trace_id(self) -> str:
        return self.TRACE_ID

    def create_score(self, **kw: Any) -> None:
        self.scores.append(kw)

    def shutdown(self) -> None:
        pass


def as_langfuse(fake: FakeLangfuse) -> Langfuse:
    return cast(Langfuse, fake)


async def test_llm_call_becomes_generation_with_usage_and_cost() -> None:
    fake = FakeLangfuse()
    turn = LLMTurn(
        text="", calls=[call("git_grep", pattern="x")], input_tokens=1000, output_tokens=100
    )
    llm = TracedLLM(FakeLLM([turn]), as_langfuse(fake), "gpt-6-luna")

    assert await llm.respond(instructions="", items=[], tools=[]) is turn
    (gen,) = fake.observations
    assert gen.start["as_type"] == "generation"
    update = gen.updates[0]
    assert update["usage_details"] == {"input": 1000, "output": 100}
    assert update["cost_details"] == pytest.approx({"input": 0.0001, "output": 0.00005})
    assert update["output"]["tool_calls"] == [{"name": "git_grep", "arguments": '{"pattern": "x"}'}]


async def test_tool_call_becomes_span_and_tool_errors_are_marked() -> None:
    async def ok(text: str) -> str:
        return f"found {text}"

    async def bad(text: str) -> str:
        raise ToolError("no such file")

    fake = FakeLangfuse()
    params = schema({"text": {"type": "string"}}, ["text"])
    good, broken = traced_tools(
        [Tool("ok", "", params, ok), Tool("bad", "", params, bad)], as_langfuse(fake)
    )

    assert await good.fn(text="x") == "found x"
    with pytest.raises(ToolError):
        await broken.fn(text="y")

    ok_span, bad_span = fake.observations
    assert ok_span.start == {"name": "ok", "as_type": "tool", "input": {"text": "x"}}
    assert ok_span.updates == [{"output": "found x"}]
    assert bad_span.updates == [{"level": "WARNING", "status_message": "no such file"}]


def test_question_trace_is_noop_without_langfuse() -> None:
    with question_trace(None, question="q", user="u", session="s") as trace:
        assert trace.trace_id is None


def test_ids_are_hashed_with_a_key() -> None:
    assert pseudonym(42, "k1") == pseudonym(42, "k1")
    assert pseudonym(42, "k1") != pseudonym(42, "k2")
    assert pseudonym("42:7", "k1") != pseudonym(42, "k1")
    assert "42" not in pseudonym(42, "k1")


def test_langfuse_refuses_to_start_without_a_hash_key() -> None:
    no_key = Settings(
        langfuse_public_key="pk", langfuse_secret_key="sk", user_hash_key="", telegram_bot_secret=""
    )
    with pytest.raises(RuntimeError, match="USER_HASH_KEY"):
        make_langfuse(no_key)
    assert make_langfuse(Settings(langfuse_public_key="", langfuse_secret_key="")) is None


def test_hash_key_falls_back_to_bot_secret() -> None:
    assert Settings(user_hash_key="", telegram_bot_secret="s").hash_key == "s"
    assert Settings(user_hash_key="k", telegram_bot_secret="s").hash_key == "k"

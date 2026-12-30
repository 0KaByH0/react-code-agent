"""Langfuse: a trace per question, a generation per LLM call, a span per tool, 👍/👎 scores.

The LLM and the tools are wrapped from the outside, so the agent loop knows nothing about
Langfuse. Without keys in .env everything works the same, just without traces.
"""

import hashlib
import hmac
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from langfuse import Langfuse, LangfuseAgent, propagate_attributes

from app.agent.llm import LLM, LLMTurn, ToolCall
from app.agent.loop import AgentResult
from app.config import Settings
from app.pricing import PRICES_PER_M
from app.tools.base import Tool, ToolError, ToolFn

FEEDBACK_SCORE = "user_feedback"


def make_langfuse(s: Settings) -> Langfuse | None:
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    if not s.hash_key:
        # Without a key the HMAC is a plain hash, and Telegram ids are easy to brute-force
        raise RuntimeError(
            "Langfuse is enabled, but USER_HASH_KEY and TELEGRAM_BOT_SECRET are both empty: "
            "set one of them so user ids can be pseudonymized"
        )
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        base_url=s.langfuse_base_url,
    )


def pseudonym(value: int | str, key: str) -> str:
    """Telegram ids never reach a third-party service as is. HMAC, since ids are easy to guess."""
    return hmac.new(key.encode(), str(value).encode(), hashlib.sha256).hexdigest()[:16]


class TracedLLM:
    """Every model call becomes a generation with tokens and cost."""

    def __init__(self, inner: LLM, lf: Langfuse, model: str) -> None:
        self.inner = inner
        self.lf = lf
        self.model = model

    async def respond(self, *, instructions: str, items: list[Any], tools: list[Tool]) -> LLMTurn:
        with self.lf.start_as_current_observation(
            name="llm", as_type="generation", model=self.model, metadata={"items": len(items)}
        ) as gen:
            turn = await self.inner.respond(instructions=instructions, items=items, tools=tools)
            gen.update(
                output={
                    "text": turn.text,
                    "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in turn.calls],
                },
                usage_details={"input": turn.input_tokens, "output": turn.output_tokens},
                cost_details=_cost(self.model, turn.input_tokens, turn.output_tokens),
            )
            return turn

    def user_item(self, text: str) -> Any:
        return self.inner.user_item(text)

    def assistant_item(self, text: str) -> Any:
        return self.inner.assistant_item(text)

    def tool_result_item(self, call: ToolCall, output: str) -> Any:
        return self.inner.tool_result_item(call, output)


def traced_tools(tools: list[Tool], lf: Langfuse) -> list[Tool]:
    return [replace(t, fn=_traced_fn(t, lf)) for t in tools]


def _traced_fn(tool: Tool, lf: Langfuse) -> ToolFn:
    async def fn(**kwargs: Any) -> str:
        with lf.start_as_current_observation(name=tool.name, as_type="tool", input=kwargs) as span:
            try:
                output = await tool.fn(**kwargs)
            except ToolError as e:
                span.update(level="WARNING", status_message=str(e))
                raise
            span.update(output=output)
            return output

    return fn


@dataclass
class QuestionTrace:
    trace_id: str | None = None
    _root: LangfuseAgent | None = None

    def fail(self, err: Exception) -> None:
        if self._root is not None:
            self._root.update(level="ERROR", status_message=f"{type(err).__name__}: {err}")

    def finish(self, result: AgentResult, model: str) -> None:
        if self._root is None:
            return
        self._root.update(
            output=result.answer,
            metadata={
                "stopped": result.stopped,
                "steps": result.steps,
                "tool_calls": len(result.tool_calls),
                "cost_usd": sum(_cost(model, result.input_tokens, result.output_tokens).values()),
            },
        )


@contextmanager
def question_trace(
    lf: Langfuse | None, *, question: str, user: str, session: str
) -> Iterator[QuestionTrace]:
    """One trace per question; user and session give cost and quality breakdowns in Langfuse.

    user and session must already be pseudonymized: see pseudonym().
    """
    if lf is None:
        yield QuestionTrace()
        return
    with propagate_attributes(user_id=user, session_id=session, trace_name="question"):
        with lf.start_as_current_observation(
            name="question", as_type="agent", input=question
        ) as root:
            yield QuestionTrace(lf.get_current_trace_id(), root)


def score_feedback(lf: Langfuse, *, trace_id: str, user: str, positive: bool) -> None:
    # One score per trace and user: a second click changes the score instead of adding one
    lf.create_score(
        name=FEEDBACK_SCORE,
        value=1.0 if positive else 0.0,
        data_type="BOOLEAN",
        trace_id=trace_id,
        score_id=f"{trace_id}-{user}",
    )


def _cost(model: str, input_tokens: int, output_tokens: int) -> dict[str, float]:
    price = PRICES_PER_M.get(model)
    if price is None:
        return {}
    return {
        "input": input_tokens * price[0] / 1_000_000,
        "output": output_tokens * price[1] / 1_000_000,
    }

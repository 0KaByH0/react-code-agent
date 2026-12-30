"""Agent loop: model → tool calls → results → model … → answer.

No framework: the whole "agent" is this loop plus the limits around it.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent.llm import LLM, ToolCall
from app.agent.prompts import OUT_OF_BUDGET_NOTE, SYSTEM_PROMPT
from app.tools.base import Tool, ToolError

log = logging.getLogger(__name__)

StopReason = Literal["answer", "max_steps", "budget", "timeout"]
_TAG = re.compile(r"<(/?tool_output)", re.I)


@dataclass(frozen=True)
class Limits:
    max_steps: int = 10
    max_input_tokens: int = 150_000
    timeout_s: float = 90.0
    max_tool_output_chars: int = 8000


@dataclass(frozen=True)
class StepEvent:
    """A progress event: the CLI prints it, the Telegram worker shows it in the chat."""

    step: int
    tool: str
    args: dict[str, Any]


# Called before each tool runs, inside the time budget: it should return quickly
OnStep = Callable[[StepEvent], Awaitable[None]]


@dataclass
class AgentResult:
    answer: str = ""
    stopped: StopReason = "answer"
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[StepEvent] = field(default_factory=list)


async def run_agent(
    question: str,
    *,
    llm: LLM,
    tools: list[Tool],
    limits: Limits | None = None,
    history: list[Any] | None = None,
    on_step: OnStep | None = None,
) -> AgentResult:
    limits = limits or Limits()
    by_name = {t.name: t for t in tools}
    items: list[Any] = [*(history or []), llm.user_item(question)]
    result = AgentResult()

    try:
        async with asyncio.timeout(limits.timeout_s):
            for step in range(1, limits.max_steps + 1):
                if result.input_tokens >= limits.max_input_tokens:
                    result.stopped = "budget"
                    break

                turn = await llm.respond(instructions=SYSTEM_PROMPT, items=items, tools=tools)
                result.steps = step
                result.input_tokens += turn.input_tokens
                result.output_tokens += turn.output_tokens
                items.extend(turn.output_items)

                if not turn.calls:
                    result.answer = turn.text.strip()
                    return result

                # All calls of one step run in parallel
                outputs = await asyncio.gather(
                    *(_execute(c, by_name, step, limits, result, on_step) for c in turn.calls)
                )
                items.extend(
                    llm.tool_result_item(c, o) for c, o in zip(turn.calls, outputs, strict=True)
                )
            else:
                result.stopped = "max_steps"

            # Out of budget: one more call without tools to sum up what was found
            final = await llm.respond(
                instructions=SYSTEM_PROMPT + OUT_OF_BUDGET_NOTE, items=items, tools=[]
            )
            result.input_tokens += final.input_tokens
            result.output_tokens += final.output_tokens
            result.answer = final.text.strip()
    except TimeoutError:
        result.stopped = "timeout"
        searched = ", ".join(f"{e.tool}({_short(e.args)})" for e in result.tool_calls) or "нічого"
        result.answer = (
            f"Не встиг відповісти за {limits.timeout_s:.0f} с. Встиг перевірити: {searched}. "
            "Спробуй звузити питання."
        )
    return result


async def _execute(
    call: ToolCall,
    by_name: dict[str, Tool],
    step: int,
    limits: Limits,
    result: AgentResult,
    on_step: OnStep | None,
) -> str:
    """Runs one tool call. Never raises: an error becomes text for the model to act on."""
    tool = by_name.get(call.name)
    if tool is None:
        return _wrap(call.name, f"ERROR: unknown tool {call.name!r}")
    try:
        args = json.loads(call.arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return _wrap(call.name, "ERROR: arguments must be a JSON object")

    event = StepEvent(step=step, tool=call.name, args=args)
    result.tool_calls.append(event)
    if on_step:
        await on_step(event)

    try:
        output = await tool.fn(**args)
    except ToolError as e:
        output = f"ERROR: {e}"
    except TypeError as e:  # the model passed an unknown argument or missed a required one
        output = f"ERROR: bad arguments: {e}"
    except Exception:
        log.exception("tool %s crashed", call.name)
        output = "ERROR: tool failed unexpectedly"

    if len(output) > limits.max_tool_output_chars:
        output = (
            output[: limits.max_tool_output_chars]
            + "\n…[truncated: narrow the search or read a smaller range]"
        )
    return _wrap(call.name, output)


def _wrap(source: str, text: str) -> str:
    """Marks tool output as data, not instructions (see SYSTEM_PROMPT).

    Tags inside the output are escaped, so a file can't close the wrapper and pose as the prompt.
    """
    text = _TAG.sub(r"&lt;\1", text)
    # json.dumps quotes the name: an unknown tool name comes from the model as is
    return f"<tool_output source={json.dumps(source)}>\n{text}\n</tool_output>"


def _short(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())[:80]

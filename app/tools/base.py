"""The tool description the model sees, and the shared error type.

A tool = name + description + JSON Schema of its arguments + an async function.
The model sees only the first three; the agent loop calls the function.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

ToolFn = Callable[..., Awaitable[str]]


class ToolError(Exception):
    """An expected tool error (bad path, unknown ref...).

    Its text goes back to the model, so it can fix the call.
    """


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: ToolFn


def schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """A shorter way to write the JSON Schema of tool arguments."""
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }

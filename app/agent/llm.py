"""A thin layer between the agent loop and the LLM provider.

The loop works with LLMTurn / ToolCall and knows nothing about a particular API format.
That makes it easy to replace with a fake in tests, and later to add an adapter for
another provider and compare models on the same evals.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import AsyncOpenAI

from app.tools.base import Tool


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON from the model; the agent loop parses it


@dataclass
class LLMTurn:
    text: str
    calls: list[ToolCall]
    # Response items in the provider's format: they go back into the history as is.
    output_items: list[Any] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    async def respond(
        self, *, instructions: str, items: list[Any], tools: list[Tool]
    ) -> LLMTurn: ...

    def user_item(self, text: str) -> Any: ...

    def assistant_item(self, text: str) -> Any: ...

    def tool_result_item(self, call: ToolCall, output: str) -> Any: ...


class OpenAIResponsesLLM:
    """Adapter for the OpenAI Responses API (function calling)."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def respond(self, *, instructions: str, items: list[Any], tools: list[Tool]) -> LLMTurn:
        resp = await self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=items,
            tools=[
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": False,
                }
                for t in tools
            ],
        )
        calls = [
            ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
            for item in resp.output
            if item.type == "function_call"
        ]
        usage = resp.usage
        return LLMTurn(
            text=resp.output_text,
            calls=calls,
            output_items=list(resp.output),
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
        )

    def user_item(self, text: str) -> Any:
        return {"role": "user", "content": text}

    def assistant_item(self, text: str) -> Any:
        return {"role": "assistant", "content": text}

    def tool_result_item(self, call: ToolCall, output: str) -> Any:
        return {"type": "function_call_output", "call_id": call.id, "output": output}

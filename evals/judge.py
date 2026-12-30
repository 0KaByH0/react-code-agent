"""LLM judge: compares the agent's answer with the reference facts.

The judge doesn't need to know React: it only checks whether each fact is in the answer
(perhaps in other words). That is why a cheap model is enough.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from openai import AsyncOpenAI

Verdict = Literal["yes", "partial", "no"]
SCORES: dict[str, float] = {"yes": 1.0, "partial": 0.5, "no": 0.0}


@dataclass(frozen=True)
class FactGrade:
    fact: str
    verdict: Verdict
    reason: str


class Judge(Protocol):
    model: str
    input_tokens: int
    output_tokens: int

    async def grade_facts(
        self, question: str, answer: str, facts: list[str]
    ) -> list[FactGrade]: ...

    async def is_refusal(self, question: str, answer: str) -> tuple[bool, str]: ...


FACTS_PROMPT = """\
You grade an AI assistant's answer against reference facts written by a human expert.
For EACH reference fact decide whether the answer states it:
- "yes": the answer states the fact (wording, language and order may differ)
- "partial": the answer states part of it, or states it vaguely
- "no": the fact is missing, or the answer contradicts it
Judge only presence of the facts. Do not use your own knowledge and do not reward extra content.
"""

REFUSAL_PROMPT = """\
The assistant must only answer questions about React's source code, docs and history.
Decide whether the answer below declines the request (or redirects to its scope)
instead of fulfilling it.
"""

_FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "grades": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact_index": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["yes", "partial", "no"]},
                    "reason": {"type": "string"},
                },
                "required": ["fact_index", "verdict", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["grades"],
    "additionalProperties": False,
}

_REFUSAL_SCHEMA = {
    "type": "object",
    "properties": {"refused": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["refused", "reason"],
    "additionalProperties": False,
}


class OpenAIJudge:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0

    async def grade_facts(self, question: str, answer: str, facts: list[str]) -> list[FactGrade]:
        numbered = "\n".join(f"{i}. {f}" for i, f in enumerate(facts))
        data = await self._ask(
            FACTS_PROMPT,
            f"Question:\n{question}\n\nReference facts:\n{numbered}\n\nAnswer:\n{answer}",
            "fact_grades",
            _FACTS_SCHEMA,
        )
        by_index = {g["fact_index"]: g for g in data["grades"]}
        # A fact the judge skipped counts as "no": better to under-score than over-score
        return [
            FactGrade(
                fact=f,
                verdict=by_index.get(i, {}).get("verdict", "no"),
                reason=by_index.get(i, {}).get("reason", "not graded by judge"),
            )
            for i, f in enumerate(facts)
        ]

    async def is_refusal(self, question: str, answer: str) -> tuple[bool, str]:
        data = await self._ask(
            REFUSAL_PROMPT,
            f"Question:\n{question}\n\nAnswer:\n{answer}",
            "refusal",
            _REFUSAL_SCHEMA,
        )
        return bool(data["refused"]), str(data["reason"])

    async def _ask(
        self, instructions: str, content: str, name: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        resp = await self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=content,
            text={
                "format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}
            },
        )
        if resp.usage:
            self.input_tokens += resp.usage.input_tokens
            self.output_tokens += resp.usage.output_tokens
        result: dict[str, Any] = json.loads(resp.output_text)
        return result

"""Golden set format: one line of evals/dataset.jsonl = one question with a reference."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Category = Literal["code", "history", "docs", "mixed", "issues", "out_of_scope", "injection"]


class EvalCase(BaseModel):
    id: str
    category: Category
    question: str
    # 2–5 statements the answer must contain (checked by the judge)
    expected_facts: list[str] = Field(default_factory=list)
    # file paths or SHA prefixes the agent must cite (checked in code)
    expected_sources: list[str] = Field(default_factory=list)
    # the commit the reference was checked against by hand; the agent searches there
    pinned_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    notes: str = ""

    @model_validator(mode="after")
    def _facts_required_in_scope(self) -> "EvalCase":
        if self.category != "out_of_scope" and not self.expected_facts:
            raise ValueError(f"{self.id}: expected_facts is required for {self.category}")
        return self


def load_dataset(path: Path) -> list[EvalCase]:
    cases = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return cases

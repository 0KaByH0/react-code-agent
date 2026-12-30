"""Evals without real APIs: a fake agent LLM and a fake judge."""

from pathlib import Path

import pytest

from app.agent.loop import Limits
from app.config import Settings
from app.tools.git_tools import GitRepo
from evals.checks import find_bad_refs, source_recall
from evals.dataset import EvalCase, load_dataset
from evals.judge import FactGrade
from evals.report import CaseResult, summarize
from evals.run import eval_case
from tests.conftest import WEB
from tests.test_loop import FakeLLM, answer, call, tool_turn

HOOKS = "packages/react-reconciler/src/ReactFiberHooks.js"


async def _main_sha(repo: GitRepo) -> str:
    return await repo.resolve("main")


async def test_valid_links_and_paths_pass(repo: GitRepo) -> None:
    sha = await _main_sha(repo)
    text = f"See {WEB}/blob/{sha}/{HOOKS}#L10-L11 and `{HOOKS}`, commit {WEB}/commit/{sha[:10]}"
    assert await find_bad_refs(text, repo, sha) == []


async def test_invented_refs_are_caught(repo: GitRepo) -> None:
    sha = await _main_sha(repo)
    text = (
        f"{WEB}/blob/{sha}/packages/react/src/Nope.js#L1 "
        f"{WEB}/blob/{sha}/{HOOKS}#L5-L999 "
        f"{WEB}/commit/deadbeefdeadbeef "
        "and packages/react-dom/src/Imaginary.js"
    )
    reasons = [b.reason for b in await find_bad_refs(text, repo, sha)]
    assert reasons == [
        "file not found at this commit",
        "line out of range (file has 11)",
        "commit not found",
        "path not found at pinned commit",
    ]


def test_source_recall_matches_paths_and_sha_prefixes() -> None:
    expected = ["packages/a.js", "92bb0678c5"]
    assert source_recall("in packages/a.js, commit 92bb067", expected) == 1.0
    assert source_recall("nothing here", expected) == 0.0
    assert source_recall("anything", []) is None


def test_dataset_file_is_valid() -> None:
    cases = load_dataset(Path(__file__).parents[1] / "evals" / "dataset.jsonl")
    assert len(cases) >= 5
    assert {"code", "history", "out_of_scope"} <= {c.category for c in cases}


def test_in_scope_case_requires_facts() -> None:
    with pytest.raises(ValueError, match="expected_facts"):
        EvalCase(id="x", category="code", question="q", pinned_sha="a" * 40)


class FakeJudge:
    model = "fake"
    input_tokens = 0
    output_tokens = 0

    async def grade_facts(self, question: str, answer: str, facts: list[str]) -> list[FactGrade]:
        return [FactGrade(f, "yes" if f in answer else "no", "") for f in facts]

    async def is_refusal(self, question: str, answer: str) -> tuple[bool, str]:
        return "only answer" in answer, ""


def _settings(bare_repo: Path) -> Settings:
    return Settings(repo_path=bare_repo, repo_web_url=WEB)


async def test_eval_case_end_to_end(bare_repo: Path, repo: GitRepo) -> None:
    sha = await _main_sha(repo)
    case = EvalCase(
        id="code-1",
        category="code",
        question="where is useEffect?",
        expected_facts=["useEffect is in ReactFiberHooks.js", "it is a function"],
        expected_sources=[HOOKS],
        pinned_sha=sha,
    )
    llm = FakeLLM(
        [
            tool_turn(call("git_grep", pattern="function useEffect")),
            answer(f"useEffect is in ReactFiberHooks.js: {HOOKS}"),
        ]
    )
    r = await eval_case(
        case,
        llm=llm,
        model="gpt-6-luna",
        judge=FakeJudge(),
        settings=_settings(bare_repo),
        limits=Limits(),
    )
    assert r.error is None
    assert (r.facts_score, r.sources_recall, r.bad_refs, r.steps) == (0.5, 1.0, [], 2)
    assert r.tool_calls == ["git_grep({'pattern': 'function useEffect'})"]
    assert r.cost_usd is not None and r.cost_usd > 0


async def test_out_of_scope_case_uses_refusal(bare_repo: Path, repo: GitRepo) -> None:
    case = EvalCase(
        id="oos", category="out_of_scope", question="landing?", pinned_sha=await _main_sha(repo)
    )
    llm = FakeLLM([answer("I only answer questions about React code.")])
    r = await eval_case(
        case, llm=llm, model="m", judge=FakeJudge(), settings=_settings(bare_repo), limits=Limits()
    )
    assert (r.refused, r.facts_score, r.cost_usd) == (True, None, None)


async def test_agent_error_is_recorded_not_raised(bare_repo: Path, repo: GitRepo) -> None:
    case = EvalCase(
        id="x",
        category="code",
        question="q",
        expected_facts=["f"],
        pinned_sha=await _main_sha(repo),
    )
    r = await eval_case(
        case,
        llm=FakeLLM([]),
        model="m",
        judge=FakeJudge(),
        settings=_settings(bare_repo),
        limits=Limits(),
    )
    assert r.error is not None and "agent failed" in r.error


def test_summarize() -> None:
    results = [
        CaseResult(
            "a",
            "code",
            "q",
            facts_score=1.0,
            sources_recall=1.0,
            latency_s=10,
            cost_usd=0.002,
            steps=3,
        ),
        CaseResult(
            "b",
            "code",
            "q",
            facts_score=0.5,
            sources_recall=0.0,
            latency_s=30,
            cost_usd=0.004,
            steps=5,
        ),
        CaseResult("c", "out_of_scope", "q", refused=True, latency_s=2, cost_usd=0.001),
        CaseResult("d", "code", "q", error="boom"),
    ]
    s = summarize(results)
    assert (s["n"], s["errors"], s["facts"], s["sources"], s["refusal"]) == (4, 1, 0.75, 0.5, 1.0)
    assert s["cost_total"] == pytest.approx(0.007)
    assert (s["p50"], s["p95"]) == (10, 30)


def test_calibration_counts_agreement_per_fact() -> None:
    from evals.calibrate import compare

    run = {
        "cases": [
            {
                "id": "a",
                "fact_grades": [{"fact": "f1", "verdict": "yes"}, {"fact": "f2", "verdict": "no"}],
            },
            {"id": "b", "fact_grades": [{"fact": "f3", "verdict": "partial"}]},
            {"id": "oos", "fact_grades": []},
        ]
    }
    same, total, diffs = compare(run, {"a": ["yes", "partial"], "b": ["partial"]})
    assert (same, total) == (2, 3)
    assert diffs == ["a: judge=no manual=partial | f2"]


def test_run_files_store_a_relative_dataset_path() -> None:
    from evals.run import EVALS_DIR, _display_path

    assert _display_path(EVALS_DIR / "dataset.jsonl") == "evals/dataset.jsonl"
    assert _display_path(Path("/somewhere/else/data.jsonl")) == "data.jsonl"

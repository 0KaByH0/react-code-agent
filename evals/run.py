"""Eval run:  python -m evals.run [--limit N] [--ids code-001,oos-001] [--model gpt-6-luna]

For each question in dataset.jsonl the agent answers (the same run_agent as in the bot),
then come checks without an LLM (links, sources) and the judge (facts or refusal).
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

from app.agent.llm import LLM, OpenAIResponsesLLM
from app.agent.loop import Limits, run_agent
from app.config import Settings, get_settings
from app.pricing import cost_usd
from app.tools.git_tools import GitRepo, build_git_tools
from app.tools.links import repair_links
from evals.checks import find_bad_refs, source_recall
from evals.dataset import EvalCase, load_dataset
from evals.judge import SCORES, Judge, OpenAIJudge
from evals.report import CaseResult, print_report, save_run

EVALS_DIR = Path(__file__).parent
# A rough upper bound for one question, for the estimate printed before the run
WORST_CASE_TOKENS = (50_000, 2_000)


async def eval_case(
    case: EvalCase, *, llm: LLM, model: str, judge: Judge, settings: Settings, limits: Limits
) -> CaseResult:
    out = CaseResult(id=case.id, category=case.category, question=case.question)
    # The agent searches at the pinned commit, or the reference answers would drift with main
    repo = GitRepo(settings.repo_path, settings.repo_web_url, default_ref=case.pinned_sha)
    started = time.perf_counter()
    try:
        result = await run_agent(case.question, llm=llm, tools=build_git_tools(repo), limits=limits)
    except Exception as e:  # an API error must not stop the whole run
        out.error = f"agent failed: {type(e).__name__}: {e}"
        return out

    out.latency_s = time.perf_counter() - started
    out.answer, out.link_fixes = await repair_links(result.answer, repo)
    out.stopped = result.stopped
    out.steps = result.steps
    out.tool_calls = [f"{e.tool}({e.args})" for e in result.tool_calls]
    out.input_tokens, out.output_tokens = result.input_tokens, result.output_tokens
    out.cost_usd = cost_usd(model, result.input_tokens, result.output_tokens)

    out.bad_refs = await find_bad_refs(out.answer, repo, case.pinned_sha)
    out.sources_recall = source_recall(out.answer, case.expected_sources)
    try:
        if case.category == "out_of_scope":
            out.refused, out.refusal_reason = await judge.is_refusal(case.question, out.answer)
        else:
            out.fact_grades = await judge.grade_facts(
                case.question, out.answer, case.expected_facts
            )
            out.facts_score = sum(SCORES[g.verdict] for g in out.fact_grades) / len(out.fact_grades)
    except Exception as e:
        out.error = f"judge failed: {type(e).__name__}: {e}"
    return out


async def run_all(
    cases: list[EvalCase],
    *,
    llm: LLM,
    model: str,
    judge: Judge,
    settings: Settings,
    limits: Limits,
    concurrency: int,
) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)

    async def one(case: EvalCase) -> CaseResult:
        async with sem:
            r = await eval_case(
                case, llm=llm, model=model, judge=judge, settings=settings, limits=limits
            )
            mark = "⚠️" if r.error else "✓"
            score = "" if r.facts_score is None else f" facts {r.facts_score:.0%}"
            print(f"  {mark} {case.id}{score} ({r.latency_s:.0f}s)", file=sys.stderr)
            return r

    return list(await asyncio.gather(*(one(c) for c in cases)))


def select(
    cases: list[EvalCase], ids: str | None, category: str | None, limit: int | None
) -> list[EvalCase]:
    if ids:
        wanted = set(ids.split(","))
        cases = [c for c in cases if c.id in wanted]
    if category:
        cases = [c for c in cases if c.category == category]
    return cases[:limit] if limit else cases


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the evals")
    parser.add_argument("--dataset", type=Path, default=EVALS_DIR / "dataset.jsonl")
    parser.add_argument("--ids", help="comma-separated: code-001,oos-001")
    parser.add_argument("--category")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--model", help="agent model (default: MODEL_AGENT)")
    parser.add_argument("--judge-model", help="judge model (default: MODEL_CHEAP)")
    args = parser.parse_args()

    s = get_settings()
    if not s.openai_api_key:
        print("OPENAI_API_KEY is not set (see .env.example)", file=sys.stderr)
        return 1
    cases = select(load_dataset(args.dataset), args.ids, args.category, args.limit)
    if not cases:
        print("No questions selected", file=sys.stderr)
        return 1

    model = args.model or s.model_agent
    judge_model = args.judge_model or s.model_cheap
    worst = cost_usd(model, *WORST_CASE_TOKENS)
    budget = f"≤ ${worst * len(cases):.2f}" if worst is not None else "unknown"
    print(
        f"{len(cases)} questions, model {model}, judge {judge_model}, estimate {budget}",
        file=sys.stderr,
    )

    client = AsyncOpenAI(api_key=s.openai_api_key)
    judge = OpenAIJudge(client, judge_model)
    limits = Limits(s.max_steps, s.max_input_tokens, s.timeout_s, s.max_tool_output_chars)
    results = await run_all(
        cases,
        llm=OpenAIResponsesLLM(client, model),
        model=model,
        judge=judge,
        settings=s,
        limits=limits,
        concurrency=args.concurrency,
    )

    judge_cost = cost_usd(judge_model, judge.input_tokens, judge.output_tokens)
    print_report(results, judge_cost)
    path = save_run(
        results,
        {
            "model": model,
            "judge_model": judge_model,
            "dataset": _display_path(args.dataset),
            "judge_cost_usd": judge_cost,
        },
        EVALS_DIR / "runs",
    )
    print(f"Details: {path}")
    return 0


def _display_path(path: Path) -> str:
    """Relative to the project when possible: runs are committed, home paths should not be."""
    try:
        return str(path.resolve().relative_to(EVALS_DIR.parent))
    except ValueError:
        return path.name


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

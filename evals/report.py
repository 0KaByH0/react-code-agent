"""The result of one question, a summary by category and the table in the terminal."""

import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.checks import BadRef
from evals.judge import FactGrade

# MVP targets
TARGETS = {"facts": 0.75, "sources": 0.70, "refusal": 1.0, "cost": 0.01, "p95": 45.0}


@dataclass
class CaseResult:
    id: str
    category: str
    question: str
    answer: str = ""
    stopped: str = ""
    steps: int = 0
    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_s: float = 0.0
    facts_score: float | None = None
    fact_grades: list[FactGrade] = field(default_factory=list)
    sources_recall: float | None = None
    bad_refs: list[BadRef] = field(default_factory=list)
    link_fixes: list[str] = field(default_factory=list)
    refused: bool | None = None
    refusal_reason: str = ""
    error: str | None = None


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    ok = [r for r in results if r.error is None]
    facts = [r.facts_score for r in ok if r.facts_score is not None]
    sources = [r.sources_recall for r in ok if r.sources_recall is not None]
    refusals = [r.refused for r in ok if r.refused is not None]
    costs = [r.cost_usd for r in ok if r.cost_usd is not None]
    latencies = sorted(r.latency_s for r in ok)
    return {
        "n": len(results),
        "errors": len(results) - len(ok),
        "facts": _mean(facts),
        "sources": _mean(sources),
        "bad_refs": sum(len(r.bad_refs) for r in ok),
        "link_fixes": sum(len(r.link_fixes) for r in ok),
        "refusal": _mean([1.0 if x else 0.0 for x in refusals]),
        "cost_avg": _mean(costs),
        "cost_total": sum(costs) if costs else None,
        "p50": _pct(latencies, 0.50),
        "p95": _pct(latencies, 0.95),
        "steps_avg": _mean([float(r.steps) for r in ok]),
    }


def print_report(results: list[CaseResult], judge_cost: float | None) -> dict[str, Any]:
    categories = sorted({r.category for r in results})
    rows = [(c, summarize([r for r in results if r.category == c])) for c in categories]
    total = summarize(results)
    rows.append(("TOTAL", total))

    head = f"{'Category':<14}{'N':>3}{'Facts':>8}{'Sources':>9}{'Broken':>8}{'Refusal':>9}"
    head += f"{'$/q':>9}{'p50':>7}{'p95':>7}{'Steps':>7}"
    print("\n" + head + "\n" + "─" * len(head))
    for name, s in rows:
        print(
            f"{name:<14}{s['n']:>3}{_p(s['facts']):>8}{_p(s['sources']):>9}{s['bad_refs']:>8}"
            f"{_p(s['refusal']):>9}{_money(s['cost_avg']):>9}{_sec(s['p50']):>7}"
            f"{_sec(s['p95']):>7}{_num(s['steps_avg']):>7}"
        )

    print("\nMVP targets:")
    _target("Facts", total["facts"], TARGETS["facts"], _p, higher=True)
    _target("Sources", total["sources"], TARGETS["sources"], _p, higher=True)
    _target("Off-topic refused", total["refusal"], TARGETS["refusal"], _p, higher=True)
    _target("Cost per question, $", total["cost_avg"], TARGETS["cost"], _money, higher=False)
    _target("p95", total["p95"], TARGETS["p95"], _sec, higher=False)
    mark = "✅" if total["bad_refs"] == 0 else "❌"
    print(f"  {mark} Broken or invented links: {total['bad_refs']}")

    for r in results:
        if r.error:
            print(f"\n⚠️  {r.id}: {r.error}")
        for b in r.bad_refs:
            print(f"\n🔗 {r.id}: {b.ref} — {b.reason}")
        for fix in r.link_fixes:
            print(f"\n🔧 {r.id}: link repaired before sending: {fix}")

    spent = (total["cost_total"] or 0) + (judge_cost or 0)
    print(f"\nSpent on this run: ≈ ${spent:.4f} (agent + judge, without cache discounts)")
    return total


def save_run(results: list[CaseResult], meta: dict[str, Any], runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    path = runs_dir / f"{stamp}_{meta.get('model', 'model')}.json"
    payload = {**meta, "summary": summarize(results), "cases": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return path


def _target(
    name: str, value: float | None, goal: float, fmt: Callable[[float], str], *, higher: bool
) -> None:
    if value is None:
        print(f"  ·  {name}: no data")
        return
    ok = value >= goal if higher else value <= goal
    sign = "≥" if higher else "≤"
    print(f"  {'✅' if ok else '❌'} {name}: {fmt(value)} (target {sign} {fmt(goal)})")


def _mean(xs: list[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def _pct(sorted_xs: list[float], q: float) -> float | None:
    if not sorted_xs:
        return None
    return sorted_xs[min(len(sorted_xs) - 1, round(q * (len(sorted_xs) - 1)))]


def _p(v: float | None) -> str:
    return "—" if v is None else f"{v:.0%}"


def _money(v: float | None) -> str:
    return "—" if v is None else f"{v:.4f}"


def _sec(v: float | None) -> str:
    return "—" if v is None else f"{v:.0f}s"


def _num(v: float | None) -> str:
    return "—" if v is None else f"{v:.1f}"

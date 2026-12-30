"""Judge calibration: manual fact labels against the judge's verdicts from a run.

    python -m evals.calibrate evals/runs/<run>.json evals/calibration.jsonl

Manual labels: one line = {"id": "code-001", "verdicts": ["yes", "partial", ...]},
verdicts in the order of expected_facts. Label them before looking at the judge's verdicts.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TARGET = 0.85  # agreement below 85% → the judge prompt gets rewritten


def load_manual(path: Path) -> dict[str, list[str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["id"]: r["verdicts"] for r in rows}


def compare(run: dict[str, Any], manual: dict[str, list[str]]) -> tuple[int, int, list[str]]:
    """(agreed, total facts, disagreements), only for questions labeled by hand."""
    same = total = 0
    diffs: list[str] = []
    for case in run["cases"]:
        mine = manual.get(case["id"])
        grades = case.get("fact_grades") or []
        if mine is None or not grades:
            continue
        if len(mine) != len(grades):
            raise ValueError(f"{case['id']}: {len(mine)} manual verdicts, {len(grades)} facts")
        for grade, verdict in zip(grades, mine, strict=True):
            total += 1
            if grade["verdict"] == verdict:
                same += 1
            else:
                diffs.append(
                    f"{case['id']}: judge={grade['verdict']} manual={verdict} | {grade['fact']}"
                )
    return same, total, diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Judge agreement with manual labels")
    parser.add_argument("run", type=Path)
    parser.add_argument("manual", type=Path)
    args = parser.parse_args()

    run = json.loads(args.run.read_text())
    same, total, diffs = compare(run, load_manual(args.manual))
    if not total:
        print("The run and the manual labels have no questions in common", file=sys.stderr)
        return 1
    rate = same / total
    mark = "✅" if rate >= TARGET else "❌"
    print(f"{mark} Judge agrees with manual labels: {same}/{total} facts = {rate:.0%}", end="")
    print(f" (target ≥ {TARGET:.0%})")
    for d in diffs:
        print("  ≠", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Checks without an LLM: do the links in an answer exist, and are the expected sources cited."""

import re
from dataclasses import dataclass

from app.tools.git_tools import GitRepo
from app.tools.links import commit_exists, line_count

_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
# A path without a link: `packages/react-dom/src/Foo.js` or packages/...:123
_PATH_RE = re.compile(r"\b((?:packages|scripts|compiler|fixtures)/[\w.\-/]+\.[A-Za-z]+)")


@dataclass(frozen=True)
class BadRef:
    ref: str
    reason: str


async def find_bad_refs(answer: str, repo: GitRepo, pinned_sha: str) -> list[BadRef]:
    """Every link and path in the answer that does not exist in the repository (invented)."""
    web = re.escape(repo.web_url)
    blob_re = re.compile(web + r"/blob/([0-9a-f]{7,40})/([^\s)#>\]`'\"]+)(?:#L(\d+)(?:-L(\d+))?)?")
    commit_re = re.compile(web + r"/commit/([0-9a-f]{7,40})")

    bad: list[BadRef] = []
    linked_paths: set[str] = set()

    for m in blob_re.finditer(answer):
        sha, path, start, end = m.group(1), m.group(2), m.group(3), m.group(4)
        linked_paths.add(path)
        lines = await line_count(repo, sha, path)
        if lines is None:
            bad.append(BadRef(m.group(0), "file not found at this commit"))
        elif start and int(end or start) > lines:
            bad.append(BadRef(m.group(0), f"line out of range (file has {lines})"))

    for m in commit_re.finditer(answer):
        if not await commit_exists(repo, m.group(1)):
            bad.append(BadRef(m.group(0), "commit not found"))

    for path in sorted(set(_PATH_RE.findall(answer)) - linked_paths):
        if await line_count(repo, pinned_sha, path) is None:
            bad.append(BadRef(path, "path not found at pinned commit"))
    return bad


def source_recall(answer: str, expected: list[str]) -> float | None:
    """Share of expected sources mentioned in the answer. SHAs are compared by 7 characters."""
    if not expected:
        return None
    hits = sum(1 for s in expected if (s[:7] if _SHA_RE.match(s) else s) in answer)
    return hits / len(expected)

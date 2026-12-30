"""Checks the links in an answer before it is sent (the goal is zero invented links).

The model sometimes changes a character of a SHA when it copies a permalink from tool output.
Such a link is repaired if it differs from the current commit by 1–2 characters; otherwise the
link is removed and its text is kept. File paths and line numbers are never guessed.
"""

import re

from app.tools.base import ToolError
from app.tools.git_tools import GitRepo

MAX_SHA_TYPOS = 2
_MD_LINK = re.compile(r"\[([^\]\n]*)\]\((https?://[^\s)]+)\)")


def url_pattern(repo: GitRepo) -> re.Pattern[str]:
    """A blob link (sha, path, lines) or a commit link (sha)."""
    web = re.escape(repo.web_url)
    return re.compile(
        web + r"/(?:blob/([0-9a-f]{7,40})/([^\s)#>\]`'\"]+)(?:#L(\d+)(?:-L(\d+))?)?"
        r"|commit/([0-9a-f]{7,40}))"
    )


async def line_count(repo: GitRepo, sha: str, path: str) -> int | None:
    """Number of lines of a file at a commit, or None if there is no such file or commit."""
    kind = (await repo.git("cat-file", "-t", f"{sha}:{path}", ok_codes=(0, 128))).strip()
    if kind != "blob":
        return None
    return len((await repo.git("cat-file", "blob", f"{sha}:{path}")).splitlines())


async def commit_exists(repo: GitRepo, sha: str) -> bool:
    try:
        await repo.resolve(sha)
    except ToolError:
        return False
    return True


async def repair_links(answer: str, repo: GitRepo) -> tuple[str, list[str]]:
    """(the answer with repaired links, what was changed)."""
    pattern = url_pattern(repo)
    head = await repo.resolve(None)
    fixed: dict[str, str | None] = {}  # broken url → repaired one, or None to remove it
    for m in pattern.finditer(answer):
        url = m.group(0)
        if url not in fixed:
            replacement = await _check(m, repo, head)
            if replacement != url:
                fixed[url] = replacement
    if not fixed:
        return answer, []

    def md_link(m: re.Match[str]) -> str:
        url = m.group(2)
        if url not in fixed:
            return m.group(0)
        new = fixed[url]
        return f"[{m.group(1)}]({new})" if new else m.group(1)

    def bare_link(m: re.Match[str]) -> str:
        # The same regex as above, so a short url can't match inside a longer one
        url = m.group(0)
        return (fixed[url] or "") if url in fixed else url

    text = pattern.sub(bare_link, _MD_LINK.sub(md_link, answer))  # then links outside markdown
    return text, [f"{url} → {new or 'removed'}" for url, new in fixed.items()]


async def _check(m: re.Match[str], repo: GitRepo, head: str) -> str | None:
    sha, path, start, end, commit = m.groups()
    if commit:
        if await commit_exists(repo, commit):
            return m.group(0)
        return f"{repo.web_url}/commit/{head}" if _is_typo(commit, head) else None

    last = int(end or start) if start else 0
    lines = await line_count(repo, sha, path)
    if lines is not None and last <= lines:
        return m.group(0)
    if _is_typo(sha, head):
        head_lines = await line_count(repo, head, path)
        if head_lines is not None and last <= head_lines:
            return repo.permalink(head, path, int(start) if start else None, last or None)
    return None


def _is_typo(sha: str, head: str) -> bool:
    return sum(a != b for a, b in zip(sha, head, strict=False)) <= MAX_SHA_TYPOS

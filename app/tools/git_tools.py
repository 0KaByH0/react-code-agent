"""Read-only git tools over a bare mirror of the repository.

Safety:
- git runs through create_subprocess_exec with an argument list, never a shell;
- paths are relative only, without `..`; refs are checked with `git rev-parse --verify`;
- values from the model can't start with `-`, so they can't become git options.
"""

import asyncio
import re
from pathlib import Path

from app.tools.base import Tool, ToolError, schema

MAX_GREP_MATCHES = 200
MAX_READ_LINES = 400
MAX_DIR_ENTRIES = 300
MAX_LOG_COMMITS = 50
MAX_BLAME_LINES = 200
MAX_LINE_CHARS = 300  # minified files have lines of hundreds of KB

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_SINCE_RE = re.compile(r"^[\w\-:. ]{1,40}$")


class GitRepo:
    def __init__(
        self, path: Path, web_url: str, default_ref: str = "main", timeout_s: float = 10.0
    ) -> None:
        self.path = path
        self.web_url = web_url.rstrip("/")
        self.default_ref = default_ref
        self.timeout_s = timeout_s

    async def git(self, *args: str, ok_codes: tuple[int, ...] = (0,)) -> str:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(self.path),
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), self.timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise ToolError(
                f"git {args[0]} ran longer than {self.timeout_s:.0f}s, narrow the query"
            ) from None
        if proc.returncode not in ok_codes:
            msg = err.decode(errors="replace").strip()[:500]
            raise ToolError(f"git {args[0]} failed: {msg}")
        return out.decode(errors="replace")

    async def resolve(self, ref: str | None) -> str:
        """ref (branch, tag, sha) → full commit sha."""
        ref = (ref or self.default_ref).strip()
        if not ref or ref.startswith("-") or _CONTROL_CHARS.search(ref) or " " in ref:
            raise ToolError(f"invalid ref: {ref!r}")
        out = await self.git(
            "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", ok_codes=(0, 1)
        )
        sha = out.strip()
        if not sha:
            raise ToolError(f"ref not found: {ref!r}")
        return sha

    def permalink(
        self, sha: str, path: str, start: int | None = None, end: int | None = None
    ) -> str:
        url = f"{self.web_url}/blob/{sha}/{path}"
        if start is not None:
            url += f"#L{start}" + (f"-L{end}" if end and end != start else "")
        return url


def check_path(path: str | None, *, allow_empty: bool = False) -> str:
    """A relative path inside the repo. Raises ToolError on anything suspicious."""
    path = (path or "").strip()
    if path.startswith("/"):
        raise ToolError(f"absolute paths are not allowed: {path!r}")
    path = path.rstrip("/")
    if not path:
        if allow_empty:
            return ""
        raise ToolError("path is required")
    if (
        path.startswith(("-", ":", "~"))
        or "\\" in path
        or _CONTROL_CHARS.search(path)
        or ".." in path.split("/")
    ):
        raise ToolError(f"invalid path: {path!r}")
    return path


def _clip(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " …"


def _pathspec(glob: str) -> str:
    return f":(glob){glob}" if "*" in glob or "?" in glob else glob


def build_git_tools(repo: GitRepo) -> list[Tool]:
    async def git_grep(pattern: str, path_glob: str | None = None, ref: str | None = None) -> str:
        if not pattern:
            raise ToolError("pattern is required")
        sha = await repo.resolve(ref)
        args = ["grep", "-n", "-I", "-E", "--no-color", "-e", pattern, sha]
        if path_glob:
            args += ["--", _pathspec(check_path(path_glob))]
        out = await repo.git(*args, ok_codes=(0, 1))  # 1 = no matches
        lines = [_clip(line.removeprefix(f"{sha}:")) for line in out.splitlines()]
        if not lines:
            return f"No matches for {pattern!r} at {sha[:10]}."
        shown = lines[:MAX_GREP_MATCHES]
        header = f"commit {sha}: {len(lines)} matches"
        if len(lines) > len(shown):
            header += f" (showing first {len(shown)}, narrow with path_glob)"
        return header + "\n" + "\n".join(shown)

    async def read_file(
        path: str, start: int = 1, end: int | None = None, ref: str | None = None
    ) -> str:
        path = check_path(path)
        if end is not None and end < start:
            raise ToolError(f"end ({end}) must not be less than start ({start})")
        sha = await repo.resolve(ref)
        kind = (await repo.git("cat-file", "-t", f"{sha}:{path}")).strip()
        if kind != "blob":
            raise ToolError(f"{path} is a {kind}, use list_dir")
        lines = (await repo.git("cat-file", "blob", f"{sha}:{path}")).splitlines()
        start = max(1, start)
        end = min(len(lines), end or start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        if start > len(lines):
            raise ToolError(f"{path} has only {len(lines)} lines")
        body = "\n".join(f"{n:>5}| {_clip(lines[n - 1])}" for n in range(start, end + 1))
        return (
            f"{path} lines {start}-{end} of {len(lines)}\n"
            f"permalink: {repo.permalink(sha, path, start, end)}\n{body}"
        )

    async def list_dir(path: str = "", ref: str | None = None) -> str:
        path = check_path(path, allow_empty=True)
        sha = await repo.resolve(ref)
        args = ["ls-tree", sha] + (["--", path + "/"] if path else [])
        entries = []
        for line in (await repo.git(*args)).splitlines():
            meta, name = line.split("\t", 1)
            entries.append(name + ("/" if meta.split()[1] == "tree" else ""))
        if not entries:
            raise ToolError(f"directory not found: {path!r}")
        extra = len(entries) - MAX_DIR_ENTRIES
        more = f"\n… and {extra} more" if extra > 0 else ""
        return "\n".join(entries[:MAX_DIR_ENTRIES]) + more

    async def git_log(
        path: str | None = None,
        since: str | None = None,
        grep: str | None = None,
        range: str | None = None,
    ) -> str:
        args = [
            "log",
            "--no-color",
            "--date=short",
            "--abbrev=10",
            f"-n{MAX_LOG_COMMITS}",
            "--format=%h %ad %an: %s",
        ]
        if since:
            if not _SINCE_RE.match(since):
                raise ToolError(f"invalid since: {since!r}")
            args.append(f"--since={since}")
        if grep:
            args += ["-i", f"--grep={grep}"]
        if range and ".." in range:
            left, right = range.split("..", 1)
            args.append(f"{await repo.resolve(left)}..{await repo.resolve(right.lstrip('.'))}")
        else:
            args.append(await repo.resolve(range))
        if path:
            args += ["--", check_path(path)]
        out = (await repo.git(*args)).strip()
        return out or "No commits match."

    async def git_show(sha: str, path: str | None = None) -> str:
        full = await repo.resolve(sha)
        args = ["show", "--no-color", "--stat", "--patch", "--format=fuller", full]
        if path:
            args += ["--", check_path(path)]
        return f"commit url: {repo.web_url}/commit/{full}\n" + await repo.git(*args)

    async def git_blame(path: str, start: int, end: int, ref: str | None = None) -> str:
        path = check_path(path)
        sha = await repo.resolve(ref)
        start = max(1, start)
        end = min(max(start, end), start + MAX_BLAME_LINES - 1)
        out = await repo.git("blame", "--date=short", "-L", f"{start},{end}", sha, "--", path)
        return f"permalink: {repo.permalink(sha, path, start, end)}\n{out}"

    ref_prop = {"type": "string", "description": "Branch, tag or commit. Default: main."}
    return [
        Tool(
            name="git_grep",
            description=(
                "Search the repository source with an extended regex (git grep -E). "
                "Returns path:line:text. Use path_glob like 'packages/react-reconciler/**' "
                "to narrow noisy searches."
            ),
            parameters=schema(
                {
                    "pattern": {"type": "string"},
                    "path_glob": {"type": "string", "description": "Optional pathspec glob."},
                    "ref": ref_prop,
                },
                ["pattern"],
            ),
            fn=git_grep,
        ),
        Tool(
            name="read_file",
            description=(
                f"Read lines of a file with line numbers (max {MAX_READ_LINES} lines per call). "
                "Returns a GitHub permalink: cite it in the answer."
            ),
            parameters=schema(
                {
                    "path": {"type": "string"},
                    "start": {"type": "integer", "minimum": 1},
                    "end": {"type": "integer", "minimum": 1},
                    "ref": ref_prop,
                },
                ["path"],
            ),
            fn=read_file,
        ),
        Tool(
            name="list_dir",
            description="List a directory. Subdirectories end with '/'. Empty path = repo root.",
            parameters=schema({"path": {"type": "string"}, "ref": ref_prop}, []),
            fn=list_dir,
        ),
        Tool(
            name="git_log",
            description=(
                f"Commit history, newest first (max {MAX_LOG_COMMITS}). Filter by path, "
                "since ('2024-01-01', '3 months ago'), message grep, or range 'v18.3.1..v19.0.0'."
            ),
            parameters=schema(
                {
                    "path": {"type": "string"},
                    "since": {"type": "string"},
                    "grep": {"type": "string"},
                    "range": {"type": "string"},
                },
                [],
            ),
            fn=git_log,
        ),
        Tool(
            name="git_show",
            description="Show a commit: message, author, changed files and diff. Optional path.",
            parameters=schema({"sha": {"type": "string"}, "path": {"type": "string"}}, ["sha"]),
            fn=git_show,
        ),
        Tool(
            name="git_blame",
            description=f"Who last changed each line, and in which commit (max {MAX_BLAME_LINES}).",
            parameters=schema(
                {
                    "path": {"type": "string"},
                    "start": {"type": "integer", "minimum": 1},
                    "end": {"type": "integer", "minimum": 1},
                    "ref": ref_prop,
                },
                ["path", "start", "end"],
            ),
            fn=git_blame,
        ),
    ]

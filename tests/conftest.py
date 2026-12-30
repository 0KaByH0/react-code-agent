import os
import subprocess
from pathlib import Path

import pytest

from app.tools.git_tools import GitRepo

WEB = "https://github.com/example/repo"


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Ada",
        "GIT_AUTHOR_EMAIL": "ada@example.com",
        "GIT_COMMITTER_NAME": "Ada",
        "GIT_COMMITTER_EMAIL": "ada@example.com",
        "GIT_AUTHOR_DATE": "2024-01-02T10:00:00",
        "GIT_COMMITTER_DATE": "2024-01-02T10:00:00",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture(scope="session")
def bare_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny React-like repository: two commits, a tag, a bare mirror."""
    work = tmp_path_factory.mktemp("work")
    _git(work, "init", "-q", "-b", "main")
    hooks = work / "packages/react-reconciler/src"
    hooks.mkdir(parents=True)
    (hooks / "ReactFiberHooks.js").write_text(
        "\n".join(f"// line {i}" for i in range(1, 11)) + "\nfunction useEffect() {}\n"
    )
    (work / "README.md").write_text("# React\n")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "Initial hooks")
    _git(work, "tag", "v1.0.0")

    (hooks / "ReactFiberCommitWork.js").write_text("function commitHookEffectListUnmount() {}\n")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "Add effect cleanup in commit phase")

    bare = tmp_path_factory.mktemp("mirror") / "repo.git"
    subprocess.run(["git", "clone", "-q", "--mirror", str(work), str(bare)], check=True)
    return bare


@pytest.fixture
def repo(bare_repo: Path) -> GitRepo:
    return GitRepo(bare_repo, WEB)

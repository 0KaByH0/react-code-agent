import pytest

from app.tools.base import Tool, ToolError
from app.tools.git_tools import GitRepo, build_git_tools, check_path


@pytest.fixture
def tools(repo: GitRepo) -> dict[str, Tool]:
    return {t.name: t for t in build_git_tools(repo)}


async def test_grep_finds_match_without_sha_prefix(tools: dict[str, Tool]) -> None:
    out = await tools["git_grep"].fn(pattern="function useEffect")
    assert "packages/react-reconciler/src/ReactFiberHooks.js:11:function useEffect" in out
    assert "1 matches" in out


async def test_grep_path_glob_and_no_matches(tools: dict[str, Tool]) -> None:
    out = await tools["git_grep"].fn(pattern="function", path_glob="packages/**/*Commit*")
    assert "ReactFiberCommitWork.js" in out and "ReactFiberHooks.js" not in out
    assert "No matches" in await tools["git_grep"].fn(pattern="doesNotExist123")


async def test_grep_pattern_that_looks_like_option_is_literal(tools: dict[str, Tool]) -> None:
    assert "No matches" in await tools["git_grep"].fn(pattern="--help")


async def test_grep_at_old_tag(tools: dict[str, Tool]) -> None:
    out = await tools["git_grep"].fn(pattern="commitHookEffect", ref="v1.0.0")
    assert "No matches" in out


async def test_read_file_numbers_lines_and_gives_permalink(
    tools: dict[str, Tool], repo: GitRepo
) -> None:
    out = await tools["read_file"].fn(
        path="packages/react-reconciler/src/ReactFiberHooks.js", start=10, end=11
    )
    sha = await repo.resolve("main")
    assert f"/blob/{sha}/packages/react-reconciler/src/ReactFiberHooks.js#L10-L11" in out
    assert "   11| function useEffect() {}" in out
    assert "line 9" not in out


async def test_read_file_on_directory_is_error(tools: dict[str, Tool]) -> None:
    with pytest.raises(ToolError, match="list_dir"):
        await tools["read_file"].fn(path="packages")


async def test_list_dir(tools: dict[str, Tool]) -> None:
    root = await tools["list_dir"].fn()
    assert "packages/" in root.splitlines() and "README.md" in root.splitlines()
    sub = await tools["list_dir"].fn(path="packages/react-reconciler/src")
    assert "ReactFiberHooks.js" in sub


async def test_git_log_range_grep_and_path(tools: dict[str, Tool]) -> None:
    out = await tools["git_log"].fn(range="v1.0.0..main")
    assert "Add effect cleanup" in out and "Initial hooks" not in out
    assert "Initial hooks" in await tools["git_log"].fn(grep="initial")
    assert "Initial hooks" in await tools["git_log"].fn(path="README.md")


async def test_git_show_and_blame(tools: dict[str, Tool]) -> None:
    show = await tools["git_show"].fn(sha="v1.0.0")
    assert "Initial hooks" in show and "commit url: https://github.com/example/repo/commit/" in show
    blame = await tools["git_blame"].fn(path="README.md", start=1, end=1)
    assert "Ada" in blame and "# React" in blame


@pytest.mark.parametrize(
    "bad", ["../etc/passwd", "/etc/passwd", "a/../../b", "-rf", ":(top)x", "a\x00b", "~/x"]
)
def test_check_path_rejects_traversal_and_magic(bad: str) -> None:
    with pytest.raises(ToolError):
        check_path(bad)


@pytest.mark.parametrize("bad", ["--output=/tmp/x", "main; rm -rf /", "nope-branch", "a\nb"])
async def test_resolve_rejects_bad_refs(repo: GitRepo, bad: str) -> None:
    with pytest.raises(ToolError):
        await repo.resolve(bad)


async def test_invalid_since_rejected(tools: dict[str, Tool]) -> None:
    with pytest.raises(ToolError):
        await tools["git_log"].fn(since="$(whoami)")


async def test_read_file_rejects_reversed_range(tools: dict[str, Tool]) -> None:
    with pytest.raises(ToolError, match="must not be less"):
        await tools["read_file"].fn(path="README.md", start=5, end=2)

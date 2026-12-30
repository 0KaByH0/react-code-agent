"""Link check before sending: broken SHAs are repaired or the link is removed."""

from app.tools.git_tools import GitRepo
from app.tools.links import repair_links
from tests.conftest import WEB

PATH = "packages/react-reconciler/src/ReactFiberHooks.js"


def typo(sha: str) -> str:
    return sha[:20] + ("0" if sha[20] != "0" else "1") + sha[21:]


async def test_valid_links_are_untouched(repo: GitRepo) -> None:
    head = await repo.resolve(None)
    answer = f"Див. [Hooks]({WEB}/blob/{head}/{PATH}#L2-L5) і [коміт]({WEB}/commit/{head})."
    assert await repair_links(answer, repo) == (answer, [])


async def test_sha_typo_is_fixed_to_current_commit(repo: GitRepo) -> None:
    head = await repo.resolve(None)
    answer = f"[Hooks]({WEB}/blob/{typo(head)}/{PATH}#L2-L5)"
    fixed, fixes = await repair_links(answer, repo)
    assert fixed == f"[Hooks]({WEB}/blob/{head}/{PATH}#L2-L5)"
    assert len(fixes) == 1


async def test_invented_link_is_removed_but_text_kept(repo: GitRepo) -> None:
    answer = f"Див. [Hooks]({WEB}/blob/{'f' * 40}/{PATH}#L2) і [коміт]({WEB}/commit/{'e' * 40})."
    fixed, fixes = await repair_links(answer, repo)
    assert fixed == "Див. Hooks і коміт."
    assert len(fixes) == 2


async def test_line_out_of_range_is_removed(repo: GitRepo) -> None:
    head = await repo.resolve(None)
    answer = f"[Hooks]({WEB}/blob/{head}/{PATH}#L500-L510)"
    assert (await repair_links(answer, repo))[0] == "Hooks"


async def test_commit_typo_is_fixed(repo: GitRepo) -> None:
    head = await repo.resolve(None)
    fixed, _ = await repair_links(f"коміт {WEB}/commit/{typo(head)}", repo)
    assert fixed == f"коміт {WEB}/commit/{head}"


async def test_removing_a_bare_url_does_not_cut_a_longer_one(repo: GitRepo) -> None:
    head = await repo.resolve(None)
    broken, valid = f"{WEB}/blob/{head}/README", f"{WEB}/blob/{head}/README.md"
    fixed, fixes = await repair_links(f"{broken} and {valid}", repo)
    assert fixed == f" and {valid}"
    assert fixes == [f"{broken} → removed"]

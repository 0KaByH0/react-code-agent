"""The worker with fake Redis, Telegram and LLM: limits, progress, memory, feedback."""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from app import observability
from app.agent.loop import Limits
from app.tools.git_tools import GitRepo
from app.worker import tasks
from tests.test_loop import FakeLLM, _echo, answer, call, make, tool_turn
from tests.test_observability import FakeLangfuse


class FakePipeline:
    """Queues commands like redis-py does and runs them on execute()."""

    def __init__(self, redis: "FakeRedis") -> None:
        self.redis = redis
        self.ops: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> "FakePipeline":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __getattr__(self, name: str) -> Callable[..., "FakePipeline"]:
        def queue(*args: Any) -> "FakePipeline":
            self.ops.append((name, args))
            return self

        return queue

    async def execute(self) -> list[Any]:
        return [await getattr(self.redis, name)(*args) for name, args in self.ops]


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return FakePipeline(self)

    async def set(self, name: str, value: Any, *, nx: bool, ex: int) -> bool | None:
        if nx and name in self.data:
            return None
        self.data[name] = value
        return True

    async def incr(self, name: str) -> int:
        self.data[name] = int(self.data.get(name, 0)) + 1
        return int(self.data[name])

    async def expire(self, name: str, seconds: int) -> None:
        pass

    async def delete(self, name: str) -> None:
        self.data.pop(name, None)

    async def rpush(self, name: str, *values: str) -> None:
        self.data.setdefault(name, []).extend(values)

    async def ltrim(self, name: str, start: int, end: int) -> None:
        self.data[name] = await self.lrange(name, start, end)

    async def lrange(self, name: str, start: int, end: int) -> list[str]:
        items: list[str] = self.data.get(name, [])
        return items[start:] if end == -1 else items[start : end + 1]


class FakeTelegram:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.threads: list[int | None] = []
        self.delivered: list[tuple[str, int]] = []
        self.buttons: list[dict[str, Any] | None] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def send(
        self, chat_id: int, text: str, *, thread_id: int | None = None, **kw: Any
    ) -> int:
        self.sent.append(text)
        self.threads.append(thread_id)
        return 100 + len(self.sent)

    async def edit(self, chat_id: int, message_id: int, text: str, **kw: Any) -> None:
        pass

    async def deliver(
        self,
        chat_id: int,
        markdown: str,
        *,
        progress_id: int,
        thread_id: int | None = None,
        buttons: dict[str, Any] | None = None,
    ) -> None:
        self.delivered.append((markdown, progress_id))
        self.threads.append(thread_id)
        self.buttons.append(buttons)

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((method, params or {}))


TASK = {"chat_id": 1, "message_id": 10, "user_id": 2, "conversation_id": "1:2", "text": "Де X?"}


MakeCtx = Callable[[FakeLLM], dict[str, Any]]


@pytest.fixture
def make_ctx(repo: GitRepo) -> MakeCtx:
    def make(llm: FakeLLM) -> dict[str, Any]:
        return {
            "redis": FakeRedis(),
            "tg": FakeTelegram(),
            "llm": llm,
            "tools": [],
            "limits": Limits(),
            "job_id": "job-1",
            "repo": repo,
            "hash_key": "test-key",
        }

    return make


async def test_answer_replaces_progress_message_and_releases_lock(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(FakeLLM([answer("Ось тут: `foo`")]))
    assert await tasks.process_question(ctx, TASK) == "answered"
    assert ctx["tg"].sent == ["🔍 Шукаю…"]
    assert ctx["tg"].delivered == [("Ось тут: `foo`", 101)]
    assert "user:2:active" not in ctx["redis"].data


async def test_commands_do_not_call_llm(make_ctx: MakeCtx) -> None:
    llm = FakeLLM([])
    ctx = make_ctx(llm)
    assert await tasks.process_question(ctx, {**TASK, "text": "/start"}) == "help"
    assert llm.calls == []
    assert ctx["tg"].sent == [tasks.HELP]


async def test_second_question_while_first_is_running_is_rejected(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(FakeLLM([]))
    ctx["redis"].data["user:2:active"] = "other-job"
    assert await tasks.process_question(ctx, TASK) == "busy"
    assert ctx["redis"].data["user:2:active"] == "other-job"


async def test_daily_limit(make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tasks.settings, "rate_limit_per_day", 1)
    ctx = make_ctx(FakeLLM([answer("перша")]))
    assert await tasks.process_question(ctx, TASK) == "answered"
    assert await tasks.process_question(ctx, TASK) == "rate_limited"
    assert "user:2:active" not in ctx["redis"].data


async def test_agent_failure_is_reported_to_user(make_ctx: MakeCtx) -> None:
    class BrokenLLM(FakeLLM):
        async def respond(self, **kw: Any) -> Any:
            raise RuntimeError("401 from provider")

    ctx = make_ctx(BrokenLLM([]))
    assert await tasks.process_question(ctx, TASK) == "error"
    assert ctx["tg"].delivered == []
    assert "user:2:active" not in ctx["redis"].data


async def test_replies_stay_in_the_topic(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(FakeLLM([answer("ok")]))
    await tasks.process_question(ctx, {**TASK, "thread_id": 77})
    assert ctx["tg"].threads == [77, 77]  # "Searching…" and the final answer


async def test_without_langfuse_there_are_no_feedback_buttons(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(FakeLLM([answer("ok")]))
    await tasks.process_question(ctx, TASK)
    assert ctx["tg"].buttons == [None]


async def test_traced_answer_gets_feedback_buttons_and_trace_output(make_ctx: MakeCtx) -> None:
    lf = FakeLangfuse()
    ctx = {**make_ctx(FakeLLM([answer("Ось відповідь")])), "lf": lf}
    assert await tasks.process_question(ctx, TASK) == "answered"

    (root,) = lf.observations
    assert root.start == {"name": "question", "as_type": "agent", "input": "Де X?"}
    assert root.updates[0]["output"] == "Ось відповідь"
    (markup,) = ctx["tg"].buttons
    assert markup is not None
    assert markup["inline_keyboard"][0][0]["callback_data"] == f"fb:{lf.TRACE_ID}:1"


async def test_feedback_click_scores_trace_and_marks_choice(make_ctx: MakeCtx) -> None:
    lf = FakeLangfuse()
    ctx = {**make_ctx(FakeLLM([])), "lf": lf}
    fb = {
        "callback_id": "cb1",
        "chat_id": 1,
        "message_id": 55,
        "user_id": 2,
        "trace_id": lf.TRACE_ID,
        "positive": False,
    }
    assert await tasks.process_feedback(ctx, fb) == "scored"

    (score,) = lf.scores
    assert score["trace_id"] == lf.TRACE_ID and score["value"] == 0.0
    methods = [m for m, _ in ctx["tg"].calls]
    assert methods == ["answerCallbackQuery", "editMessageReplyMarkup"]
    markup = ctx["tg"].calls[1][1]["reply_markup"]["inline_keyboard"][0]
    assert [b["text"] for b in markup] == ["👍", "👎 ✓"]


async def test_follow_up_question_sees_previous_answer(make_ctx: MakeCtx) -> None:
    llm = FakeLLM([answer("useEffect додав Andrew Clark"), answer("ще useState")])
    ctx = make_ctx(llm)
    await tasks.process_question(ctx, {**TASK, "text": "хто написав useEffect?"})
    await tasks.process_question(ctx, {**TASK, "text": "що ще він додав?"})

    assert llm.calls[1]["items"] == [
        {"role": "user", "content": "хто написав useEffect?"},
        {"role": "assistant", "content": "useEffect додав Andrew Clark"},
        {"role": "user", "content": "що ще він додав?"},
    ]


async def test_other_conversation_does_not_see_history(make_ctx: MakeCtx) -> None:
    llm = FakeLLM([answer("перша"), answer("друга")])
    ctx = make_ctx(llm)
    await tasks.process_question(ctx, {**TASK, "conversation_id": "1:t10"})
    await tasks.process_question(ctx, {**TASK, "conversation_id": "1:t11"})
    assert len(llm.calls[1]["items"]) == 1


async def test_reset_forgets_conversation(make_ctx: MakeCtx) -> None:
    llm = FakeLLM([answer("перша"), answer("друга")])
    ctx = make_ctx(llm)
    await tasks.process_question(ctx, TASK)
    assert await tasks.process_question(ctx, {**TASK, "text": "/reset"}) == "reset"
    await tasks.process_question(ctx, TASK)
    assert len(llm.calls[1]["items"]) == 1


async def test_broken_link_is_fixed_before_sending(make_ctx: MakeCtx, repo: GitRepo) -> None:
    head = await repo.resolve(None)
    broken = head[:20] + ("0" if head[20] != "0" else "1") + head[21:]
    path = "packages/react-reconciler/src/ReactFiberHooks.js"
    ctx = make_ctx(FakeLLM([answer(f"[Hooks]({repo.web_url}/blob/{broken}/{path}#L2)")]))
    await tasks.process_question(ctx, TASK)
    assert ctx["tg"].delivered[0][0] == f"[Hooks]({repo.web_url}/blob/{head}/{path}#L2)"


async def test_langfuse_gets_pseudonyms_not_telegram_ids(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    @contextmanager
    def capture(**kw: Any) -> Iterator[None]:
        seen.update(kw)
        yield

    monkeypatch.setattr(observability, "propagate_attributes", capture)
    ctx = {**make_ctx(FakeLLM([answer("ok")])), "lf": FakeLangfuse()}
    task = {**TASK, "chat_id": 123456789, "user_id": 123456789, "conversation_id": "123456789:1"}
    await tasks.process_question(ctx, task)

    assert seen["user_id"] == observability.pseudonym(123456789, "test-key")
    assert seen["session_id"] == observability.pseudonym("123456789:1", "test-key")
    assert "123456789" not in seen["user_id"] + seen["session_id"]


async def test_slow_progress_edit_does_not_block_the_agent(make_ctx: MakeCtx) -> None:
    class SlowTelegram(FakeTelegram):
        def __init__(self) -> None:
            super().__init__()
            self.edits: list[str] = []

        async def edit(self, chat_id: int, message_id: int, text: str, **kw: Any) -> None:
            await asyncio.sleep(0.3)
            self.edits.append(text)

    ctx = make_ctx(FakeLLM([tool_turn(call("echo", text="x")), answer("ok")]))
    ctx["tg"], ctx["tools"] = SlowTelegram(), [make("echo", _echo)]
    ctx["limits"] = Limits(timeout_s=0.2)  # less than one progress edit takes
    assert await tasks.process_question(ctx, TASK) == "answered"
    # The edit ran in the background and finished before the answer was delivered
    assert ctx["tg"].edits == ["🔍 echo(text='x')…"]
    assert ctx["tg"].delivered == [("ok", 101)]


async def test_click_is_answered_even_if_scoring_fails(make_ctx: MakeCtx) -> None:
    class BrokenLangfuse(FakeLangfuse):
        def create_score(self, **kw: Any) -> None:
            raise RuntimeError("Langfuse is down")

    ctx = {**make_ctx(FakeLLM([])), "lf": BrokenLangfuse()}
    fb = {"callback_id": "cb1", "chat_id": 1, "message_id": 55, "user_id": 2, "positive": True}
    assert await tasks.process_feedback(ctx, {**fb, "trace_id": "a" * 32}) == "error"
    ((method, params),) = ctx["tg"].calls  # answered, and the ✓ mark is not set
    assert method == "answerCallbackQuery" and "Не вдалося" in params["text"]

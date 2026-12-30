"""ARQ worker: question from the queue → agent → answer in Telegram, with tracing and feedback.

Run: arq app.worker.tasks.WorkerSettings
"""

import asyncio
import logging
import time
from typing import Any

import httpx
from arq.connections import RedisSettings
from openai import AsyncOpenAI

from app.agent.llm import LLM, OpenAIResponsesLLM
from app.agent.loop import Limits, StepEvent, run_agent
from app.agent.memory import ConversationMemory, as_history
from app.channels.telegram import TelegramClient, TelegramError, feedback_keyboard
from app.config import get_settings
from app.observability import (
    TracedLLM,
    make_langfuse,
    pseudonym,
    question_trace,
    score_feedback,
    traced_tools,
)
from app.tools.git_tools import GitRepo, build_git_tools
from app.tools.links import repair_links

log = logging.getLogger("app.worker")
settings = get_settings()

# Bot replies are in Ukrainian: the bot is made for Ukrainian-speaking developers
HELP = (
    "Відповідаю на питання про код facebook/react: де щось реалізовано, "
    "коли і чому це змінилось. Кожне твердження — з посиланням на файл або коміт.\n\n"
    "Приклади:\n"
    "• Де React запускає cleanup для useEffect?\n"
    "• Як реалізовано useDeferredValue?\n"
    "• Коли useEffectEvent перевели з experimental у canary?\n\n"
    "Я пам'ятаю попередні питання в розмові, тож можна уточнювати: «а коли це змінили?». "
    "Кожна гілка чату — окрема розмова. /reset — почати з чистого аркуша."
)
PROGRESS_EVERY_S = 1.5
JOB_TIMEOUT_S = 150
# The lock outlives the job a little: if the worker dies, the user is not stuck forever
ACTIVE_TTL_S = JOB_TIMEOUT_S + 30


async def startup(ctx: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs URLs with the bot token
    s = settings
    lf = make_langfuse(s)  # fails fast if Langfuse is on but ids can't be pseudonymized
    ctx["http"] = httpx.AsyncClient()
    ctx["tg"] = TelegramClient(s.telegram_bot_token, ctx["http"])
    ctx["limits"] = Limits(s.max_steps, s.max_input_tokens, s.timeout_s, s.max_tool_output_chars)
    llm: LLM = OpenAIResponsesLLM(AsyncOpenAI(api_key=s.openai_api_key), s.model_agent)
    ctx["repo"] = GitRepo(s.repo_path, s.repo_web_url, s.default_ref)
    tools = build_git_tools(ctx["repo"])
    if lf is not None:
        llm, tools = TracedLLM(llm, lf, s.model_agent), traced_tools(tools, lf)
        log.info("Langfuse tracing → %s", s.langfuse_base_url)
    ctx["lf"], ctx["llm"], ctx["tools"], ctx["hash_key"] = lf, llm, tools, s.hash_key


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["http"].aclose()
    if ctx.get("lf"):
        ctx["lf"].shutdown()  # flush traces still in the buffer


async def process_question(ctx: dict[str, Any], task: dict[str, Any]) -> str:
    tg: TelegramClient = ctx["tg"]
    redis = ctx["redis"]
    user_id, text = task["user_id"], task["text"].strip()

    if text.startswith("/"):  # commands are handled without the LLM
        if text.split()[0].split("@")[0].lower() == "/reset":
            await ConversationMemory(redis).reset(task["conversation_id"])
            await _send(tg, task, "Почнімо спочатку: попередню розмову я забув.")
            return "reset"
        await _send(tg, task, HELP)
        return "help"

    # The bot is public: one active question and N per day protect the API bill
    active_key = f"user:{user_id}:active"
    if not await redis.set(active_key, ctx["job_id"], nx=True, ex=ACTIVE_TTL_S):
        await _send(tg, task, "⏳ Ще шукаю відповідь на попереднє питання.", quote=True)
        return "busy"
    try:
        day_key = f"user:{user_id}:day:{time.strftime('%Y-%m-%d')}"
        used = await redis.incr(day_key)
        await redis.expire(day_key, 2 * 24 * 3600)
        if used > settings.rate_limit_per_day:
            await _send(tg, task, f"Ліміт {settings.rate_limit_per_day} питань на добу вичерпано.")
            return "rate_limited"
        return await _answer(ctx, task)
    finally:
        await redis.delete(active_key)


async def _answer(ctx: dict[str, Any], task: dict[str, Any]) -> str:
    tg: TelegramClient = ctx["tg"]
    chat_id = task["chat_id"]
    # Show "Searching…" right away, then the current step, at most once every 1.5 s
    progress_id = await _send(tg, task, "🔍 Шукаю…", quote=True)
    last_edit = 0.0
    edits: set[asyncio.Task[None]] = set()

    async def show(text: str) -> None:
        try:
            await tg.edit(chat_id, progress_id, text)
        except (TelegramError, httpx.HTTPError) as err:
            log.debug("progress edit failed: %s", err)

    async def on_step(e: StepEvent) -> None:
        # In the background: a slow Telegram must not eat the agent's time budget
        nonlocal last_edit
        if time.monotonic() - last_edit < PROGRESS_EVERY_S:
            return
        last_edit = time.monotonic()
        edit = asyncio.create_task(show(f"🔍 {e.tool}({_short(e.args)})…"))
        edits.add(edit)
        edit.add_done_callback(edits.discard)

    memory = ConversationMemory(ctx["redis"])
    history = as_history(await memory.load(task["conversation_id"]), ctx["llm"])
    started = time.monotonic()
    with question_trace(
        ctx.get("lf"),
        question=task["text"],
        user=pseudonym(task["user_id"], ctx["hash_key"]),
        session=pseudonym(task["conversation_id"], ctx["hash_key"]),
    ) as trace:
        try:
            result = await run_agent(
                task["text"],
                llm=ctx["llm"],
                tools=ctx["tools"],
                limits=ctx["limits"],
                history=history,
                on_step=on_step,
            )
        except Exception as err:
            log.exception("agent failed on %r", task["text"][:80])
            trace.fail(err)
            await asyncio.gather(*edits, return_exceptions=True)
            await tg.edit(
                chat_id, progress_id, "❌ Внутрішня помилка, спробуй ще раз трохи пізніше."
            )
            return "error"
        result.answer, fixes = await repair_links(result.answer, ctx["repo"])
        if fixes:
            log.warning("links fixed before sending: %s", fixes)
        trace.finish(result, settings.model_agent)
    if result.answer and result.stopped != "timeout":
        await memory.append(task["conversation_id"], task["text"], result.answer)
    log.info(
        "answered in %.1fs with %d history messages: %s, %d steps, %d in / %d out tokens",
        time.monotonic() - started,
        len(history),
        result.stopped,
        result.steps,
        result.input_tokens,
        result.output_tokens,
    )
    # A late progress edit must not overwrite the answer in the same message
    await asyncio.gather(*edits, return_exceptions=True)
    await tg.deliver(
        chat_id,
        result.answer or "Не вдалося сформувати відповідь.",
        progress_id=progress_id,
        thread_id=task.get("thread_id"),
        buttons=feedback_keyboard(trace.trace_id) if trace.trace_id else None,
    )
    return "answered"


async def process_feedback(ctx: dict[str, Any], fb: dict[str, Any]) -> str:
    """👍/👎 under an answer → a score on its trace in Langfuse."""
    tg: TelegramClient = ctx["tg"]
    lf = ctx.get("lf")
    if lf is None:
        await _answer_callback(tg, fb, "Оцінки зараз не збираються")
        return "disabled"
    try:
        user = pseudonym(fb["user_id"], ctx["hash_key"])
        score_feedback(lf, trace_id=fb["trace_id"], user=user, positive=fb["positive"])
    except Exception:
        log.exception("could not save feedback for trace %s", fb["trace_id"])
        # Answer the click anyway, or the button keeps spinning
        await _answer_callback(tg, fb, "Не вдалося зберегти оцінку, спробуй пізніше")
        return "error"
    await _answer_callback(tg, fb, "Дякую за оцінку!")
    try:
        await tg.call(
            "editMessageReplyMarkup",
            {
                "chat_id": fb["chat_id"],
                "message_id": fb["message_id"],
                "reply_markup": feedback_keyboard(fb["trace_id"], chosen=fb["positive"]),
            },
        )
    except TelegramError as err:  # a second click on the same button: "message is not modified"
        log.debug("feedback markup: %s", err)
    return "scored"


async def _answer_callback(tg: TelegramClient, fb: dict[str, Any], text: str) -> None:
    await tg.call("answerCallbackQuery", {"callback_query_id": fb["callback_id"], "text": text})


async def _send(tg: TelegramClient, task: dict[str, Any], text: str, *, quote: bool = False) -> int:
    """Reply in the same chat and the same thread (topic) the question came from."""
    return await tg.send(
        task["chat_id"],
        text,
        thread_id=task.get("thread_id"),
        reply_to=task["message_id"] if quote else None,
    )


def _short(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())[:60]


class WorkerSettings:
    functions = [process_question, process_feedback]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    job_timeout = JOB_TIMEOUT_S
    max_jobs = 10

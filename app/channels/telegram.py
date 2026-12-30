"""Telegram Bot API: sending and editing messages, formatting and splitting long answers."""

import html
import logging
import re
from typing import Any

import httpx

log = logging.getLogger(__name__)

# Telegram counts its 4096 characters after parsing HTML; the margin covers escaping and ```.
MAX_CHUNK = 3500

_FENCE = re.compile(r"```[^\n`]*\n?(.*?)```", re.S)
_BOLD_CODE = re.compile(r"\*\*(`[^`\n]+`)\*\*")
_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.M)
_SLOT = re.compile(r"\x00(\d+)\x00")


class TelegramError(Exception):
    pass


def feedback_keyboard(trace_id: str, chosen: bool | None = None) -> dict[str, Any]:
    """👍/👎 buttons under an answer; callback_data ≤ 64 bytes: "fb:" + 32 hex + ":1"."""

    def button(positive: bool) -> dict[str, str]:
        mark = " ✓" if chosen is positive else ""
        return {
            "text": ("👍" if positive else "👎") + mark,
            "callback_data": f"fb:{trace_id}:{int(positive)}",
        }

    return {"inline_keyboard": [[button(True), button(False)]]}


def parse_feedback(data: str) -> tuple[str, bool] | None:
    prefix, _, rest = data.partition(":")
    trace_id, _, value = rest.partition(":")
    if prefix != "fb" or not trace_id or value not in ("0", "1"):
        return None
    return trace_id, value == "1"


def md_to_html(md: str) -> str:
    """The subset of Markdown the model writes → HTML that Telegram accepts.

    Telegram does not allow code inside b or a, so such wrappers are removed.
    """
    slots: list[str] = []

    def keep(fragment: str) -> str:
        slots.append(fragment)
        return f"\x00{len(slots) - 1}\x00"

    text = _FENCE.sub(lambda m: keep(f"<pre>{html.escape(m[1].rstrip())}</pre>"), md)
    text = _BOLD_CODE.sub(r"\1", text)
    text = _LINK.sub(
        lambda m: keep(f'<a href="{html.escape(m[2])}">{html.escape(m[1].replace("`", ""))}</a>'),
        text,
    )
    text = _CODE.sub(lambda m: keep(f"<code>{html.escape(m[1])}</code>"), text)
    text = html.escape(text, quote=False)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _HEADING.sub(r"<b>\1</b>", text)
    return _SLOT.sub(lambda m: slots[int(m[1])], text)


def split_message(text: str, limit: int = MAX_CHUNK) -> list[str]:
    """Splits by paragraphs, then by lines, as a last resort hard. Code blocks stay closed."""
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = rest.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunk, rest = rest[:cut].rstrip(), rest[cut:].lstrip("\n")
        if chunk.count("```") % 2:
            chunk += "\n```"
            rest = "```\n" + rest
        chunks.append(chunk)
    if rest:
        chunks.append(rest)
    return chunks


class TelegramClient:
    def __init__(self, token: str, http: httpx.AsyncClient) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self._http = http

    async def call(
        self, method: str, params: dict[str, Any] | None = None, *, http_timeout: float = 15
    ) -> Any:
        resp = await self._http.post(
            f"{self._base}/{method}", json=params or {}, timeout=http_timeout
        )
        try:
            data = resp.json()
        except ValueError:  # e.g. an HTML error page from a proxy in front of the API
            raise TelegramError(f"{method}: HTTP {resp.status_code}, not JSON") from None
        if not isinstance(data, dict):
            raise TelegramError(f"{method}: HTTP {resp.status_code}, unexpected reply")
        if not data.get("ok"):
            raise TelegramError(f"{method}: {data.get('description')}")
        return data["result"]

    async def send(
        self,
        chat_id: int,
        text: str,
        *,
        html_mode: bool = False,
        reply_to: int | None = None,
        thread_id: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> int:
        params: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        }
        if html_mode:
            params["parse_mode"] = "HTML"
        if thread_id:
            params["message_thread_id"] = thread_id
        if reply_markup:
            params["reply_markup"] = reply_markup
        if reply_to:
            params["reply_parameters"] = {
                "message_id": reply_to,
                "allow_sending_without_reply": True,
            }
        msg = await self.call("sendMessage", params)
        return int(msg["message_id"])

    async def edit(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        html_mode: bool = False,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        params: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        }
        if html_mode:
            params["parse_mode"] = "HTML"
        if reply_markup:
            params["reply_markup"] = reply_markup
        await self.call("editMessageText", params)

    async def deliver(
        self,
        chat_id: int,
        markdown: str,
        *,
        progress_id: int,
        thread_id: int | None = None,
        buttons: dict[str, Any] | None = None,
    ) -> None:
        """The first part replaces "Searching…", the rest are sent separately; buttons go last."""
        chunks = split_message(markdown)
        for i, chunk in enumerate(chunks):
            markup = buttons if i == len(chunks) - 1 else None
            await self._put(chat_id, chunk, progress_id if i == 0 else None, thread_id, markup)

    async def _put(
        self,
        chat_id: int,
        chunk: str,
        message_id: int | None,
        thread_id: int | None,
        markup: dict[str, Any] | None,
    ) -> None:
        for text, html_mode in ((md_to_html(chunk), True), (chunk, False)):
            try:
                if message_id is None:
                    await self.send(
                        chat_id, text, html_mode=html_mode, thread_id=thread_id, reply_markup=markup
                    )
                else:
                    await self.edit(
                        chat_id, message_id, text, html_mode=html_mode, reply_markup=markup
                    )
                return
            except TelegramError as e:
                if not html_mode:
                    raise
                # The model may write markup Telegram can't parse: plain text is better than nothing
                log.warning("HTML rejected (%s), sending plain text", e)

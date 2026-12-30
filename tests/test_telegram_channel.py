"""Formatting and splitting answers for Telegram, and the API client."""

import httpx
import pytest

from app.channels.telegram import (
    TelegramClient,
    TelegramError,
    feedback_keyboard,
    md_to_html,
    parse_feedback,
    split_message,
)


def test_md_to_html_escapes_and_formats() -> None:
    md = (
        "**Відповідь:** `a < b` у [`Hooks.js`](https://github.com/x?a=1&b=2)\n\n"
        "```js\nif (a < b) {}\n```"
    )
    assert md_to_html(md) == (
        '<b>Відповідь:</b> <code>a &lt; b</code> у <a href="https://github.com/x?a=1&amp;b=2">'
        "Hooks.js</a>\n\n<pre>if (a &lt; b) {}</pre>"
    )


def test_md_to_html_unwraps_bold_code() -> None:
    # Telegram does not accept code inside b
    assert md_to_html("**`useEffect`** & co") == "<code>useEffect</code> &amp; co"


def test_split_keeps_short_text() -> None:
    assert split_message("abc", limit=10) == ["abc"]


def test_split_prefers_paragraphs() -> None:
    assert split_message("a" * 6 + "\n\n" + "b" * 6, limit=10) == ["a" * 6, "b" * 6]


def test_split_by_lines_loses_nothing() -> None:
    text = "\n".join(f"line {i}" for i in range(500))
    parts = split_message(text, limit=100)
    assert all(len(p) <= 100 for p in parts)
    assert "\n".join(parts) == text


def test_split_hard_cuts_a_long_line() -> None:
    assert split_message("x" * 250, limit=100) == ["x" * 100, "x" * 100, "x" * 50]


def test_split_does_not_break_code_block() -> None:
    parts = split_message("```\n" + "\n".join(["x = 1"] * 30) + "\n```", limit=60)
    assert len(parts) > 1
    assert all(p.count("```") % 2 == 0 for p in parts)


def test_feedback_buttons_roundtrip_and_fit_telegram_limit() -> None:
    trace_id = "f" * 32
    for button, positive in zip(
        feedback_keyboard(trace_id)["inline_keyboard"][0], (True, False), strict=True
    ):
        assert len(button["callback_data"].encode()) <= 64
        assert parse_feedback(button["callback_data"]) == (trace_id, positive)
    assert parse_feedback("fb:abc:2") is None
    assert parse_feedback("other:abc:1") is None


async def test_client_turns_non_json_reply_into_telegram_error() -> None:
    def proxy_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(proxy_error)) as http:
        with pytest.raises(TelegramError, match="HTTP 502"):
            await TelegramClient("token", http).call("getUpdates")


async def test_client_turns_json_that_is_not_an_object_into_telegram_error() -> None:
    def odd_reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(odd_reply)) as http:
        with pytest.raises(TelegramError, match="unexpected reply"):
            await TelegramClient("token", http).call("getMe")


async def test_client_raises_on_api_error() -> None:
    def api_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"ok": False, "description": "chat not found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(api_error)) as http:
        with pytest.raises(TelegramError, match="chat not found"):
            await TelegramClient("token", http).call("sendMessage")

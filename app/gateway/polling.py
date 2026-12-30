"""Local run without a public URL: long polling instead of the webhook.

Telegram can't reach localhost, so we fetch updates ourselves (getUpdates)
and put them in the same queue as the webhook does. Run: python -m app.gateway.polling
"""

import asyncio
import logging
from contextlib import suppress

import httpx
from arq import create_pool
from arq.connections import RedisSettings

from app.channels.telegram import TelegramClient, TelegramError
from app.config import get_settings
from app.gateway.updates import enqueue_once, extract_job

log = logging.getLogger("app.polling")
POLL_TIMEOUT_S = 30


async def main() -> None:
    s = get_settings()
    queue = await create_pool(RedisSettings.from_dsn(s.redis_url))
    async with httpx.AsyncClient() as http:
        tg = TelegramClient(s.telegram_bot_token, http)
        me = await tg.call("getMe")
        await tg.call("deleteWebhook")  # getUpdates does not work while a webhook is set
        log.info("Polling as @%s: message the bot in Telegram. Ctrl+C to stop.", me["username"])
        offset = 0
        while True:
            try:
                updates = await tg.call(
                    "getUpdates",
                    {
                        "offset": offset,
                        "timeout": POLL_TIMEOUT_S,
                        "allowed_updates": ["message", "callback_query"],
                    },
                    http_timeout=POLL_TIMEOUT_S + 10,
                )
            except (httpx.HTTPError, TelegramError) as e:
                log.warning("getUpdates: %s", e)
                await asyncio.sleep(3)
                continue
            for update in updates:
                offset = update["update_id"] + 1
                job = extract_job(update)
                if job and await enqueue_once(queue, update["update_id"], *job):
                    log.info("→ %s: %s", job[0], job[1].get("text", "")[:80])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs URLs with the bot token
    with suppress(KeyboardInterrupt):
        asyncio.run(main())

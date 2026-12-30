"""FastAPI gateway for production: the Telegram webhook.

It computes nothing: it checks the secret, puts the job in the queue and returns 200 at once.
Locally app.gateway.polling is used instead.
"""

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import FastAPI, HTTPException, Request

from app.config import get_settings
from app.gateway.updates import enqueue_once, extract_job

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # One pool per process, created before the first request (tests put a fake here)
    if getattr(app.state, "arq", None) is None:
        app.state.arq = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    yield
    await app.state.arq.aclose()


app = FastAPI(title="React Code Agent Gateway", lifespan=lifespan)


def verify_telegram_secret(request: Request) -> None:
    """Without a configured secret the webhook is closed to everyone."""
    got = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    expected = settings.telegram_bot_secret
    if not expected or not hmac.compare_digest(got.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid secret")


@app.post("/telegram/webhook")
async def telegram_webhook(request: Request) -> dict[str, str]:
    verify_telegram_secret(request)
    try:
        update: Any = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="Body is not JSON") from None
    # Anything we can't use still gets 200: otherwise Telegram retries it again and again
    if not isinstance(update, dict) or not isinstance(update.get("update_id"), int):
        return {"status": "ignored"}
    job = extract_job(update)
    if job is not None:
        queue: ArqRedis = request.app.state.arq
        await enqueue_once(queue, update["update_id"], *job)
    return {"status": "ok"}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}

PY := .venv/bin/python

.PHONY: test lint eval eval-smoke redis worker polling gateway dev

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy app evals tests

# Full eval run: 40 questions, about $0.13 with gpt-6-luna (agent + judge)
eval:
	$(PY) -m evals.run $(ARGS)

# Quick check on 3 questions
eval-smoke:
	$(PY) -m evals.run --limit 3 $(ARGS)

# Local Redis for the queue, nothing saved to disk. Stop it with: redis-cli shutdown
redis:
	@redis-cli ping >/dev/null 2>&1 || redis-server --daemonize yes --save "" --appendonly no

worker:
	.venv/bin/arq app.worker.tasks.WorkerSettings

# Telegram can't reach localhost, so locally updates are fetched with long polling
polling:
	$(PY) -m app.gateway.polling

# Production: the webhook, needs public HTTPS
gateway:
	.venv/bin/uvicorn app.gateway.telegram:app --host 0.0.0.0 --port 8000

# The whole bot locally in one command: Redis + worker + polling. Ctrl+C stops everything
dev: redis
	@.venv/bin/arq app.worker.tasks.WorkerSettings & WORKER=$$!; \
	trap 'kill $$WORKER 2>/dev/null' EXIT INT TERM; \
	$(PY) -m app.gateway.polling

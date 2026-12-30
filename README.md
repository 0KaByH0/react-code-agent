# React Code Agent

[![CI](https://github.com/0KaByH0/react-code-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/0KaByH0/react-code-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Telegram bot that answers questions about the source code and history of
[facebook/react](https://github.com/facebook/react). It searches the repository itself and backs
its claims with GitHub permalinks to the exact file, line or commit.

Example questions:

- Where does React run the cleanup function of `useEffect`?
- How is `useDeferredValue` implemented?
- When did `useEffectEvent` move from experimental to canary?

Built in Python 3.12 with the OpenAI Responses API, FastAPI, Redis, ARQ and Langfuse. There is no
agent framework: the agent is a [loop of about 150 lines](app/agent/loop.py) with limits around it.
The bot replies in the user's language; its built-in messages and the eval questions are in
Ukrainian.

## How it works

```mermaid
flowchart LR
    T[Telegram] --> G[Gateway: webhook or polling]
    G --> Q[(Redis queue)]
    Q --> W[Worker]
    W --> A[Agent loop]
    A <--> M[LLM]
    A <--> R[Read-only git tools]
    A --> L[Link check]
    L --> T
    W -.-> F[Langfuse traces and user feedback]
```

1. The gateway drops duplicate updates and puts the question in a queue.
2. The worker runs the agent and shows its current step in the chat.
3. The agent has six tools: `git_grep`, `read_file`, `list_dir`, `git_log`, `git_show`, `git_blame`.
   Calls made in one step run in parallel.
4. Before sending, every repository link in the answer is checked against the local mirror.
5. The last 10 messages are kept in Redis for 7 days, so follow-up questions work.

## Limits and safety

- **Read-only tools.** Git runs without a shell. Paths and refs are validated, and user input can't
  become a git option.
- **Tool output is data.** It is wrapped in tags, and the prompt tells the model to ignore any
  instructions inside it. Tags inside the output are escaped, so a file can't close the wrapper.
- **Every question has a budget:** 10 steps, 150,000 input tokens, 90 seconds. When steps or tokens
  run out, the agent answers with what it has found and says what is unverified.
- **Every user has a limit:** one question at a time, 20 a day.
- **Private by default.** The webhook is closed without a secret. Telegram user and chat IDs are
  replaced with HMAC pseudonyms before they reach Langfuse, and the worker refuses to start with
  tracing on but no key to hash them with.

## Evals

[`evals/dataset.jsonl`](evals/dataset.jsonl) holds 40 questions with expected facts and sources,
pinned to one React commit so the reference answers don't go stale. Links and sources are checked in
code. Facts and refusals are graded by an LLM judge.

Latest full run (4 December 2026, `gpt-6-luna`):

| Metric | Result | Target |
|---|---|---|
| Expected facts found | 73% | 75% |
| Expected sources cited | 69% | 70% |
| Broken or invented links | 0 | 0 |
| Off-topic questions refused | 5 of 5 | all |
| Cost per question | $0.003 | $0.01 |
| Response time, p50 / p95 | 16 s / 32 s | p95 under 45 s |

Facts found by question type: code 95%, mixed 84%, history 83%, docs 66%, GitHub issues 13%.
The agent has no tools for react.dev or GitHub issues yet, which is why the last two are low.

The judge was compared with manual labels on an earlier run the same day: it agreed on 53 of 59
facts (90%). The judge runs on the same model as the agent, which could make it lenient towards
answers in its own style; the manual labels are the check on that.

## What broke

**The model changed characters in commit hashes.** Two links in an eval run led nowhere because one
character of a 40-character SHA was wrong: `…429f2f15…` instead of `…429f2b15…`. The rest of the
link was correct, so the mistake was easy to miss by eye; the link check in the evals caught it.

The fix is [`app/tools/links.py`](app/tools/links.py): if a hash differs from the current commit by
one or two characters, the link is repaired. Otherwise the link is removed and the text stays. The
code never guesses a file path. The next full run had no broken links.

## Run it

You need Python 3.12+, git, Redis, an OpenAI API key and a Telegram bot token from @BotFather.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -c requirements.lock -e ".[dev]"
cp .env.example .env              # add your keys
bash scripts/clone_mirror.sh      # local mirror of facebook/react, a large download
```

Ask one question in the terminal, without Telegram or Redis:

```bash
.venv/bin/python -m app.agent "Where does React run useEffect cleanup?"
```

Run the bot locally with Redis, the worker and long polling:

```bash
make dev
```

In production the gateway receives a webhook instead. With the mirror in `./data` and a public
HTTPS address in front of port 8000:

```bash
docker compose up -d --build
curl "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/setWebhook" \
  -d url=https://your.domain/telegram/webhook -d secret_token="$TELEGRAM_BOT_SECRET"
```

Redis is reachable only inside the compose network, and the worker mounts the mirror read-only.

## Tests

```bash
make test         # 94 tests, no network or API keys needed
make lint         # ruff and strict mypy
make eval-smoke   # 3 eval questions
make eval         # all 40 questions, about $0.13
```

The tests replace the LLM with a fake and build a small git repository, so they check the loop
limits, the git tools, link repair, the queue and the worker without calling any API. CI runs the
linters and the tests on Python 3.12 and 3.13 for every push.

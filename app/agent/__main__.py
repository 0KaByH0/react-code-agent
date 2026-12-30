"""Ask one question from the terminal: python -m app.agent "Where is useEffect cleanup?" """

import argparse
import asyncio
import sys
import time

from openai import AsyncOpenAI

from app.agent.llm import OpenAIResponsesLLM
from app.agent.loop import Limits, StepEvent, run_agent
from app.config import get_settings
from app.tools.git_tools import GitRepo, build_git_tools


async def main(question: str, model: str | None) -> int:
    s = get_settings()
    if not s.openai_api_key:
        print("OPENAI_API_KEY is not set (see .env.example)", file=sys.stderr)
        return 1
    if not s.repo_path.exists():
        print(f"No mirror at {s.repo_path}. Run scripts/clone_mirror.sh", file=sys.stderr)
        return 1

    repo = GitRepo(s.repo_path, s.repo_web_url, s.default_ref)
    llm = OpenAIResponsesLLM(AsyncOpenAI(api_key=s.openai_api_key), model or s.model_agent)
    limits = Limits(s.max_steps, s.max_input_tokens, s.timeout_s, s.max_tool_output_chars)

    async def on_step(e: StepEvent) -> None:
        args = ", ".join(f"{k}={v!r}" for k, v in e.args.items())
        print(f"  [{e.step}] {e.tool}({args})", file=sys.stderr)

    started = time.perf_counter()
    result = await run_agent(
        question, llm=llm, tools=build_git_tools(repo), limits=limits, on_step=on_step
    )
    elapsed = time.perf_counter() - started

    print(result.answer)
    print(
        f"\n— {result.stopped}, steps: {result.steps}, tool calls: {len(result.tool_calls)}, "
        f"tokens: {result.input_tokens} in / {result.output_tokens} out, {elapsed:.1f} s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask about the facebook/react source code")
    parser.add_argument("question")
    parser.add_argument("--model", help="override MODEL_AGENT")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.question, args.model)))

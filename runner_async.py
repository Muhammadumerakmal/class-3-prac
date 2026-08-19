"""
Part 3 — Runner.run inside a real async def, plus running two prompts
concurrently with asyncio.gather.

Every LLM call is a network request (I/O-bound waiting), which is exactly
what asyncio is for: the event loop can have several requests in flight
instead of blocking dead on each one in turn. Runner.run_sync (used in Parts
1-2) is a convenience wrapper around asyncio.run(Runner.run(...)) — this file
shows the underlying async call directly.
"""

import asyncio
import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()


def build_agent() -> Agent:
    # A fresh client here (rather than a module-level singleton) avoids
    # binding httpx's connection pool to whichever event loop touches it
    # first — asyncio.run() below creates a new loop each time it's called.
    client = AsyncOpenAI(
        api_key=os.getenv("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    model = OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client)
    return Agent(name="Assistant", instructions="Answer in one short sentence.", model=model)


async def run_single() -> None:
    agent = build_agent()
    result = await Runner.run(agent, "Tell me about recursion in programming.")
    console.rule("single run")
    console.print(result.final_output)


async def run_concurrent() -> None:
    agent = build_agent()
    results = await asyncio.gather(
        Runner.run(agent, "What is Python?"),
        Runner.run(agent, "What is an AI agent?"),
    )
    console.rule("concurrent run (asyncio.gather)")
    for r in results:
        console.print(r.final_output)


if __name__ == "__main__":
    asyncio.run(run_single())
    asyncio.run(run_concurrent())

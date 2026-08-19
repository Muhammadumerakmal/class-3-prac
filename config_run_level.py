"""
Part 4.2 — model configured at the RUN level via RunConfig.

The Agent itself is left unconfigured; the override applies only to one
specific Runner.run_sync(...) call. Useful for A/B testing a model without
touching the agent definition. To show the difference, this script runs the
same agent once *with* the Gemini run_config and once *without* one.
"""

import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from agents.run import RunConfig
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()
set_tracing_disabled(True)

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

run_config = RunConfig(
    model=OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client),
)

# No model= here at all — this agent has nothing to run on until a
# run_config supplies one, which is the whole point of run-level config.
agent = Agent(name="Assistant", instructions="You are a helpful assistant.")

if __name__ == "__main__":
    console.rule("with Gemini run_config")
    result = Runner.run_sync(agent, "Hello, how are you.", run_config=run_config)
    console.print(result.final_output)

    console.rule("without run_config (falls back to SDK default: OpenAI)")
    try:
        result = Runner.run_sync(agent, "Hello, how are you.")
        console.print(result.final_output)
    except Exception as exc:  # no OPENAI_API_KEY configured, most likely
        console.print(f"[yellow]Failed as expected without OPENAI_API_KEY set:[/] {exc}")

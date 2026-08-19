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

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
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
    print("--- with Gemini run_config ---")
    result = Runner.run_sync(agent, "Hello, how are you.", run_config=run_config)
    print(result.final_output)

    print("\n--- without run_config (falls back to SDK default: OpenAI) ---")
    try:
        result = Runner.run_sync(agent, "Hello, how are you.")
        print(result.final_output)
    except Exception as exc:  # no OPENAI_API_KEY configured, most likely
        print(f"Failed as expected without OPENAI_API_KEY set: {exc}")

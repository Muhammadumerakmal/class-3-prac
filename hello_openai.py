"""
Part 1 — the simplest possible agent, on the SDK's default provider (OpenAI).

No custom client, no model= override: the SDK finds OPENAI_API_KEY in the
environment on its own and talks to OpenAI's built-in default model.
"""

import sys

from agents import Agent, Runner
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji

agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "Write a haiku about recursion in programming.")
    print(result.final_output)

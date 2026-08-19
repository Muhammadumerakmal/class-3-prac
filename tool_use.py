"""
Part 5 — giving the agent tools with @function_tool.

@function_tool turns a plain Python function into something the LLM can
call: the function name becomes the tool's name, the docstring becomes its
description (what tells the LLM *when* to use it), and the type hints
generate the JSON schema for its parameters. The agent decides on its own
which tool(s) to call, and can chain more than one in a single turn.
"""

import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, function_tool
from dotenv import load_dotenv, find_dotenv
from rich.console import Console

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
model = OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client)


@function_tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"The weather in {city} is sunny and 25°C."


@function_tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


agent = Agent(
    name="Assistant",
    instructions="Use tools when they help you answer.",
    model=model,
    tools=[get_weather, add],
)

if __name__ == "__main__":
    result = Runner.run_sync(agent, "What's 42 plus 58, and what's the weather in Lahore?")
    console.print(result.final_output)

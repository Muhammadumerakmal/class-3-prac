"""
Part 8 capstone — a small CLI agent, Gemini-backed (agent-level config),
with two original tools: convert_currency and word_count.

Run it directly to fire the three test prompts below and see which tool (if
any) the agent reaches for each time.
"""

import asyncio
import os
import sys

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, function_tool
from dotenv import load_dotenv, find_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv(find_dotenv())
sys.stdout.reconfigure(encoding="utf-8")  # Windows' default console codepage can't print emoji
console = Console()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
llm_model = OpenAIChatCompletionsModel(model=os.getenv("GEMINI_MODEL"), openai_client=client)

# Hardcoded, illustrative rates only — not live data.
_RATES_TO_USD = {"USD": 1.0, "PKR": 1 / 278.0, "EUR": 1.09, "GBP": 1.27}


@function_tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies (USD, PKR, EUR, GBP) using fixed reference rates."""
    from_currency, to_currency = from_currency.upper(), to_currency.upper()
    if from_currency not in _RATES_TO_USD or to_currency not in _RATES_TO_USD:
        return f"Unsupported currency: use one of {sorted(_RATES_TO_USD)}"
    usd = amount * _RATES_TO_USD[from_currency]
    converted = usd / _RATES_TO_USD[to_currency]
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"


@function_tool
def word_count(text: str) -> int:
    """Count the number of words in a piece of text."""
    return len(text.split())


agent = Agent(
    name="Capstone Assistant",
    instructions="You are a helpful assistant. Use tools when they help you answer.",
    model=llm_model,
    tools=[convert_currency, word_count],
)

TEST_PROMPTS = [
    # Should trigger convert_currency: needs a real, non-fixed number the
    # model doesn't reliably know off the top of its head.
    "Convert 5000 PKR to USD.",
    # Should trigger word_count: the sentence itself is the tool's input.
    "How many words are in this sentence: 'the quick brown fox jumps over the lazy dog'?",
    # Should trigger neither: no live data or computation needed.
    "What's a good one-sentence description of an AI agent?",
]


async def main() -> None:
    table = Table(title="Capstone Agent — tool selection", show_lines=True)
    table.add_column("Prompt", overflow="fold")
    table.add_column("Tools called")
    table.add_column("Answer", overflow="fold")

    for prompt in TEST_PROMPTS:
        result = await Runner.run(agent, prompt)
        tools_called = [item.tool_name for item in result.new_items if item.type == "tool_call_item"]
        table.add_row(prompt, ", ".join(tools_called) or "none", result.final_output)

    console.print(table)


if __name__ == "__main__":
    asyncio.run(main())

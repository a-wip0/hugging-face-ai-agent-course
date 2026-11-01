"""Unit 1 "first agent" tutorial, rebuilt without smolagents.

Uses a local Ollama server and native tool calling instead of smolagents' CodeAgent.

Source: https://huggingface.co/learn/agents-course/en/unit1/tutorial
"""

import datetime
import json
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from huggingface_hub import InferenceClient

if TYPE_CHECKING:
    from collections.abc import Callable

MODEL = "qwen3:8b"
MAX_STEPS = 6

# Local Ollama server via its OpenAI-compatible endpoint; no HF token or credits needed.
client = InferenceClient(base_url="http://localhost:11434/v1")


def get_current_time_in_timezone(timezone: str) -> str:
    """Fetch the current local time in a specified IANA timezone."""
    try:
        local_time = datetime.datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M:%S")
    except (ZoneInfoNotFoundError, ValueError) as e:
        return f"Error fetching time for timezone '{timezone}': {e}"
    return f"The current local time in {timezone} is: {local_time}"


TOOLS: dict[str, Callable[..., str]] = {
    "get_current_time_in_timezone": get_current_time_in_timezone,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time_in_timezone",
            "description": "Fetch the current local time in a specified timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "A valid IANA timezone (e.g., 'America/New_York').",
                    },
                },
                "required": ["timezone"],
            },
        },
    },
]


def run_agent(question: str) -> str:
    """Loop: model picks a tool, we run it and feed the result back, until it answers."""
    messages: list[dict] = [{"role": "user", "content": question}]
    for _ in range(MAX_STEPS):
        message = (
            client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                # Ollama's switch to disable qwen3's thinking output.
                extra_body={"reasoning_effort": "none"},
            )
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content or ""

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": message.tool_calls,
            },
        )
        for call in message.tool_calls:
            tool = TOOLS.get(call.function.name)
            if tool is None:
                result = f"Error: unknown tool '{call.function.name}'"
            else:
                result = tool(**json.loads(call.function.arguments))
            print(f"[tool] {call.function.name}({call.function.arguments}) -> {result}")  # noqa: T201
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return f"Stopped after {MAX_STEPS} steps without a final answer."


if __name__ == "__main__":
    print(run_agent("What time is it right now in Tokyo and in New York?"))  # noqa: T201

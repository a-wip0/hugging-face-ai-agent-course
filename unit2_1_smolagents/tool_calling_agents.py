"""Unit 2.1 "Writing actions as code snippets or JSON blobs", ported to local Ollama.

A ToolCallingAgent emits each action as a JSON tool call instead of a Python snippet;
compare with the `search` example in code_agents.py, which runs the same query.

Usage: uv run unit2_1_smolagents/tool_calling_agents.py
"""

from ollama_model import ollama_model
from smolagents import ToolCallingAgent, WebSearchTool

agent = ToolCallingAgent(tools=[WebSearchTool()], model=ollama_model())

agent.run("Search for the best music recommendations for a party at the Wayne's mansion.")

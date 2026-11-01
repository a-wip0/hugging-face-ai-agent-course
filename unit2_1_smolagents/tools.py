"""Unit 2.1 "Tools", ported to local Ollama.

Skipped from the course page: `push_to_hub` (needs an HF account) and
`load_tool("m-ric/text-to-image")` (calls the paid HF Inference API).
The LangChain example uses DuckDuckGo instead of SerpAPI (needs an account and key).

Usage: uv run unit2_1_smolagents/tools.py {decorator,subclass,space,langchain,mcp}
"""

import os
import sys

from code_agents import SuperheroPartyThemeTool, catering_service_tool
from langchain_community.agent_toolkits.load_tools import load_tools
from mcp import StdioServerParameters
from ollama_model import ollama_model
from smolagents import CodeAgent, Tool, ToolCollection


def decorator() -> object:
    """Use a tool defined with the `@tool` decorator."""
    agent = CodeAgent(tools=[catering_service_tool], model=ollama_model())
    return agent.run(
        "Can you give me the name of the highest-rated catering service in Gotham City?",
    )


def subclass() -> object:
    """Use a tool defined as a `Tool` subclass."""
    agent = CodeAgent(tools=[SuperheroPartyThemeTool()], model=ollama_model())
    return agent.run(
        "What would be a good superhero party idea for a 'villain masquerade' theme?",
    )


def space() -> object:
    """Call a public Hugging Face Space as a tool (anonymous, within the free quota)."""
    image_generation_tool = Tool.from_space(
        "black-forest-labs/FLUX.1-schnell",
        name="image_generator",
        description="Generate an image from a prompt",
    )
    agent = CodeAgent(tools=[image_generation_tool], model=ollama_model())
    return agent.run(
        "Improve this prompt, then generate an image of it.",
        additional_args={
            "user_prompt": (
                "A grand superhero-themed party at Wayne Manor, "
                "with Alfred overseeing a luxurious gala"
            ),
        },
    )


def langchain() -> object:
    """Wrap a LangChain tool; DuckDuckGo stands in for the course's SerpAPI."""
    search_tool = Tool.from_langchain(load_tools(["ddg-search"])[0])
    agent = CodeAgent(tools=[search_tool], model=ollama_model())
    return agent.run(
        "Search for luxury entertainment ideas for a superhero-themed event, "
        "such as live performances and interactive experiences.",
    )


def mcp() -> object:
    """Load tools from a local MCP server (PubMed search, launched with uvx)."""
    server_parameters = StdioServerParameters(
        command="uvx",
        # pubmedmcp doesn't cap mcp, and its server code needs the 1.x FastMCP API.
        args=["--quiet", "--with", "mcp<2", "pubmedmcp@0.1.3"],
        env={"UV_PYTHON": "3.12", **os.environ},
    )
    with ToolCollection.from_mcp(server_parameters, trust_remote_code=True) as tool_collection:
        agent = CodeAgent(
            tools=[*tool_collection.tools],
            model=ollama_model(),
            add_base_tools=True,
        )
        return agent.run("Please find a remedy for hangover.")


EXAMPLES = {
    "decorator": decorator,
    "subclass": subclass,
    "space": space,
    "langchain": langchain,
    "mcp": mcp,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

"""Unit 2.2 "Using Tools in LlamaIndex", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/llama-index/tools
(code from the lesson's notebook)

Changes from the course page:
- The QueryEngineTool reuses the Chroma index from components.py (run its `ingest` first),
  with FastEmbed and local qwen3:8b instead of `HuggingFaceEmbedding` and Llama-3.2-3B on the
  HF Inference API.
- `await tool.acall(...)` runs under `asyncio.run`, since a script has no running event loop.
- `toolspec` only lists the Gmail tools, as the notebook does. Calling them would need Google
  OAuth credentials.
- `mcp`: the page's snippet expects a server on 127.0.0.1:8000/sse and calls `get_agent`,
  which isn't defined until the next lesson. Here `BasicMCPClient` launches the same PubMed MCP
  server as unit2_1_smolagents/tools.py over stdio, and the script lists its tools.
- The page only describes the utility tools (OnDemandToolLoader, LoadAndSearchToolSpec); it
  has no code for them, so there's no example here either.

Usage: uv run unit2_2_llamaindex/tools.py {function,query_engine,toolspec,mcp}
"""

import asyncio
import sys

import chromadb
from components import CHROMA_DIR, COLLECTION, embed_model
from llama_index.core import VectorStoreIndex
from llama_index.core.tools import FunctionTool, QueryEngineTool
from llama_index.tools.google import GmailToolSpec
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from llama_index.vector_stores.chroma import ChromaVectorStore
from ollama_llm import ollama_llm


def get_weather(location: str) -> str:
    """Get the weather for a given location."""
    print(f"Getting weather for {location}")  # noqa: T201
    return f"The weather in {location} is sunny"


def function_tool() -> object:
    """Wrap a plain function as a tool and call it directly, without a model."""
    tool = FunctionTool.from_defaults(
        get_weather,
        name="my_weather_tool",
        description="Useful for getting the weather for a given location.",
    )
    return tool.call("New York")


def query_engine_tool() -> object:
    """Wrap the persona index's query engine as a tool and call it."""
    if not CHROMA_DIR.exists():
        sys.exit("No index yet: run `uv run unit2_2_llamaindex/components.py ingest` first.")
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_collection = db.get_or_create_collection(COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model())
    query_engine = index.as_query_engine(llm=ollama_llm())
    tool = QueryEngineTool.from_defaults(
        query_engine=query_engine,
        name="some useful name",
        description="some useful description",
    )
    question = "Responds about research on the impact of AI on the future of work and society?"
    return asyncio.run(tool.acall(question))


def toolspec() -> object:
    """List the tools in the Gmail ToolSpec (listing needs no Google credentials)."""
    tool_spec = GmailToolSpec()
    tool_spec_list = tool_spec.to_tool_list()
    return "\n\n".join(
        f"{tool.metadata.name}: {tool.metadata.description}" for tool in tool_spec_list
    )


def mcp_tools() -> object:
    """List the tools of a local MCP server (PubMed search, launched with uvx)."""
    # pubmedmcp doesn't cap mcp, and its server code needs the 1.x FastMCP API.
    mcp_client = BasicMCPClient("uvx", args=["--quiet", "--with", "mcp<2", "pubmedmcp@0.1.3"])
    mcp_tool = McpToolSpec(client=mcp_client)
    tools = asyncio.run(mcp_tool.to_tool_list_async())
    return "\n\n".join(f"{tool.metadata.name}: {tool.metadata.description}" for tool in tools)


EXAMPLES = {
    "function": function_tool,
    "query_engine": query_engine_tool,
    "toolspec": toolspec,
    "mcp": mcp_tools,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

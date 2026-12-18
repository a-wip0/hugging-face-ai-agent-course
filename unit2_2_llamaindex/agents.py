"""Unit 2.2 "Using Agents in LlamaIndex", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/llama-index/agents
(code from the lesson's notebook)

Changes from the course page:
- Qwen2.5-Coder-32B on the HF Inference API is replaced by local qwen3:8b (`ollama_llm()`).
  Ollama reports function calling for it, so `AgentWorkflow.from_tools_or_functions` builds a
  FunctionAgent, as it does for the course's model.
- The agents run qwen3 with thinking on (`agent_llm()`). With thinking off, Ollama 0.40.6
  returned an empty reply, with no text and no tool call, for the RAG agent's `personas`
  call. It did so 7 of 7 times (3 direct requests plus the agent runs), whatever the wording.
  With thinking on, the call came through in 4 of 5 runs. The query engine inside the tool
  keeps thinking off, since it makes no tool calls.
- `memory` passes one `ChatMemoryBuffer` to both runs as well as the shared `Context`. In
  llama-index-workflows 2.26.1, a reused Context is rebuilt from its serialized state, and the
  `memory` key is deliberately left out of that ("Skipping serialization of known
  unserializable key: memory"). With the Context alone, the second run starts with empty
  memory and the agent doesn't know the name.
- The RAG agent reuses the Chroma index from components.py (run its `ingest` first), with
  FastEmbed instead of `HuggingFaceEmbedding`.
- Notebook cells use top-level `await`; here each example is a coroutine run with
  `asyncio.run`.

Status on local hardware (qwen3:8b, RTX 3060 6 GB):
- `math`: answers 8. The model sends both tool calls in one turn, so it works out
  2 + 2 = 4 itself rather than waiting for the `add` result.
- `memory`: works with the shared memory above ("Your name is Bob.").
- `rag`: calls `personas("science fiction")` in 4 of 5 runs; the fifth returned an empty
  response. None of the 10 indexed personas is about science fiction. Most answers say so, but
  one run invented a "Science Fiction Enthusiast" persona.
- `multi_agent`: the calculator ReAct agent calls `add(5, 3)` and answers 8.

Usage: uv run unit2_2_llamaindex/agents.py {math,memory,rag,multi_agent}
"""

import asyncio
import sys
from typing import TYPE_CHECKING

import chromadb
from components import CHROMA_DIR, COLLECTION, embed_model
from llama_index.core import VectorStoreIndex
from llama_index.core.agent.workflow import (
    AgentStream,
    AgentWorkflow,
    ReActAgent,
    ToolCallResult,
)
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import QueryEngineTool
from llama_index.core.workflow import Context
from llama_index.vector_stores.chroma import ChromaVectorStore
from ollama_llm import ollama_llm

if TYPE_CHECKING:
    from llama_index.llms.ollama import Ollama


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def subtract(a: int, b: int) -> int:
    """Subtract two numbers."""
    return a - b


def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


def divide(a: int, b: int) -> int:
    """Divide two numbers."""
    return a / b


def agent_llm() -> Ollama:
    """Return the agents' model: qwen3 with thinking on, so its tool calls aren't dropped."""
    return ollama_llm(thinking=True)


async def stream(handler) -> object:  # noqa: ANN001 - a WorkflowHandler
    """Print tool calls and the model's streamed text, then return the final response."""
    async for ev in handler.stream_events():
        if isinstance(ev, ToolCallResult):
            print(f"\nCalled tool: {ev.tool_name} {ev.tool_kwargs} => {ev.tool_output}")  # noqa: T201
        elif isinstance(ev, AgentStream):  # showing the thought process
            print(ev.delta, end="", flush=True)  # noqa: T201
    return await handler


def math_agent() -> AgentWorkflow:
    """Return a single agent with the four arithmetic tools."""
    return AgentWorkflow.from_tools_or_functions(
        tools_or_functions=[subtract, multiply, divide, add],
        llm=agent_llm(),
        system_prompt="You are a math agent that can add, subtract, multiply, and divide numbers using provided tools.",  # noqa: E501
    )


async def math() -> object:
    """Solve an expression that needs two tool calls in order."""
    return await stream(math_agent().run("What is (2 + 2) * 2?"))


async def memory() -> object:
    """Remember the user's name across two runs by sharing a Context (and its memory)."""
    agent = math_agent()
    ctx = Context(agent)
    memory = ChatMemoryBuffer.from_defaults()  # The Context alone loses it; see the docstring
    await agent.run("My name is Bob.", ctx=ctx, memory=memory)
    return await agent.run("What was my name again?", ctx=ctx, memory=memory)


def persona_tool() -> QueryEngineTool:
    """Return the persona index (from components.py) as a query engine tool."""
    if not CHROMA_DIR.exists():
        sys.exit("No index yet: run `uv run unit2_2_llamaindex/components.py ingest` first.")
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    vector_store = ChromaVectorStore(chroma_collection=db.get_or_create_collection(COLLECTION))
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model())
    return QueryEngineTool.from_defaults(
        query_engine=index.as_query_engine(llm=ollama_llm()),
        name="personas",
        description="descriptions for various types of personas",
        return_direct=False,
    )


async def rag() -> object:
    """Let an agent decide how to use the persona database."""
    query_engine_agent = AgentWorkflow.from_tools_or_functions(
        tools_or_functions=[persona_tool()],
        llm=agent_llm(),
        system_prompt="You are a helpful assistant that has access to a database containing persona descriptions. ",  # noqa: E501
    )
    return await stream(
        query_engine_agent.run(
            "Search the database for 'science fiction' and return some persona descriptions.",
        ),
    )


async def multi_agent() -> object:
    """Run two ReAct agents in one workflow; the calculator is the root agent."""
    llm = agent_llm()
    calculator_agent = ReActAgent(
        name="calculator",
        description="Performs basic arithmetic operations",
        system_prompt="You are a calculator assistant. Use your tools for any math operation.",
        tools=[add, subtract],
        llm=llm,
    )
    query_agent = ReActAgent(
        name="info_lookup",
        description="Looks up information about XYZ",
        system_prompt="Use your tool to query a RAG system to answer information about XYZ",
        tools=[persona_tool()],
        llm=llm,
    )
    agent = AgentWorkflow(agents=[calculator_agent, query_agent], root_agent="calculator")
    return await stream(agent.run(user_msg="Can you add 5 and 3?"))


EXAMPLES = {
    "math": math,
    "memory": memory,
    "rag": rag,
    "multi_agent": multi_agent,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(f"\n\nResponse: {asyncio.run(EXAMPLES[sys.argv[1]]())}")  # noqa: T201

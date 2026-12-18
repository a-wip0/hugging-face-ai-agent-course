# Architecture

How this repo runs the course locally, and where and why it deviates from the course code.

## Overview

```
unit1_intro/*.py ── InferenceClient ─────────────┐
                                                 ├──► Ollama  localhost:11434/v1
unit2_1_smolagents/*.py ── ollama_model() ───────┘    (qwen3:8b, qwen3-8k, qwen3-vl-16k)
    │
    ├── tools ──► DuckDuckGo search, web pages        (internet)
    │         ──► HF Space FLUX.1-schnell             (internet, anonymous quota)
    │         ──► pubmedmcp MCP server via uvx ──► PubMed API
    │
    └── telemetry.py ── OpenTelemetry ──► Langfuse  localhost:3000
                                          (Podman: web, worker, Postgres,
                                           ClickHouse, Redis, MinIO)

unit2_2_llamaindex/*.py ── ollama_llm() ──────────────► Ollama  localhost:11434 (native API, qwen3:8b)
    │
    ├── FastEmbed (ONNX, CPU) ── BAAI/bge-small-en-v1.5 embeddings
    ├── Chroma (embedded, .cache/llamaindex/alfred_chroma_db)
    │
    └── components.py trace ── OpenInference/OTLP ──► Phoenix  localhost:6006
                                                     (Podman: one container, SQLite volume)
```

## Layout

| Path | Purpose |
|---|---|
| `unit1_intro/` | Unit 1 lessons; call Ollama directly with `InferenceClient` |
| `unit2_1_smolagents/` | Unit 2.1 lessons; one script per lesson, named after the lesson URL |
| `unit2_1_smolagents/ollama_model.py` | Shared model factory that replaces the course's `InferenceClientModel()` |
| `unit2_2_llamaindex/` | Unit 2.2 lessons; same conventions as Unit 2.1 |
| `unit2_2_llamaindex/ollama_llm.py` | Shared LLM factory that replaces the course's `HuggingFaceInferenceAPI` |
| `ollama-models/qwen3-8k.Modelfile` | `qwen3:8b` with `num_ctx 8192` |
| `ollama-models/qwen3-16k.Modelfile` | `qwen3:8b` with `num_ctx 16384`, for agents that read web pages |
| `ollama-models/qwen3-vl-16k.Modelfile` | `qwen3-vl:8b-instruct` (vision) with `num_ctx 16384`, for `vision_agents.py` |
| `langfuse-stack/` | Upstream Langfuse `docker-compose.yml` (unmodified) + local override |
| `phoenix-stack/` | Arize Phoenix compose file (pinned image, localhost ports, auth and telemetry off) |
| `.cache/` (git-ignored) | Downloaded lesson inputs, the FastEmbed model, and the Chroma database |

Conventions: unit folders are `unit<N>_<topic>`, each with an `__init__.py`; scripts with several
examples dispatch on `sys.argv[1]` through an `EXAMPLES` dict. Folders that aren't Python packages
use hyphens (`langfuse-stack`, `phoenix-stack`, `ollama-models`) so they can't shadow an importable package; for
example, a `langfuse/` folder made ruff treat the `langfuse` SDK as first-party.

## Model access

Units 1 and 2.1 use Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`); Unit 2.2
uses Ollama's native API through LlamaIndex's Ollama integration.

- **Unit 1** uses `huggingface_hub.InferenceClient(base_url=...)` with `qwen3:8b`, as close to the
  course code as possible. `tutorial.py` reimplements the tutorial without smolagents: a loop over
  Ollama's native tool calling, with tools written as plain functions plus JSON schemas.
- **Unit 2.1** uses smolagents' `OpenAIServerModel` with `qwen3-8k`. The `/v1` endpoint can't set
  `num_ctx` per request and Ollama's default context is too small for smolagents' system prompt
  plus step history (2–5k tokens per call), so the context size lives in the Modelfile instead.
  `multi_agent_systems.py` uses `qwen3-16k` (via `ollama_model("qwen3-16k")`) and caps
  `VisitWebpageTool` at 6000 characters, since one uncapped page (40k characters) overflows 8k.
  On a 6 GB GPU, about 4.8 GB of either variant runs on the GPU and the rest on the CPU: measured
  18 tok/s for `qwen3-8k` and 13 tok/s for `qwen3-16k`, against 5–6 tok/s on the CPU alone.
  This script also turns thinking off (`reasoning_effort="none"`), which uses far fewer tokens.
  `vision_agents.py` uses `qwen3-vl-16k`, since qwen3 can't see images. smolagents sends images
  as OpenAI `image_url` parts, which Ollama's `/v1` accepts. Each image costs about 1.1k tokens
  whatever its size, and the task images are resent on every step. It's the `8b-instruct` tag:
  the default `qwen3-vl:8b` tag always thinks, and neither `reasoning_effort="none"` nor
  Ollama's `think: false` turns that off (one run spent 2.2k tokens thinking and returned no
  code). Loaded with a 16k context the model takes about 8 GB, so on a 6 GB GPU more than half
  runs on the CPU. It replaces qwen3 in VRAM, rather than sharing it.
- **Unit 2.2** uses `llama_index.llms.ollama.Ollama` (from LlamaHub's `llama-index-llms-ollama`)
  with `qwen3:8b`. The native API takes `context_window` (8192) per request, so it needs no
  Modelfile, and `thinking=False` turns thinking off. Ollama has no `max_tokens`; the
  equivalent is `additional_kwargs={"num_predict": ...}`. The exception is `agents.py`, whose agents
  run with thinking on (`ollama_llm(thinking=True)`). With thinking off, Ollama 0.40.6 returned an
  empty reply, with no text and no tool call, for the RAG agent's tool call (7 of 7 tries; with thinking on, 4 of 5 runs worked).

`LiteLLMModel` was used at first and dropped (see below).

## Tracing

`telemetry.py` follows the course: `get_client()` from the Langfuse SDK installs itself as the global
OpenTelemetry tracer provider, then `SmolagentsInstrumentor().instrument()` emits spans for each
agent run, step, model call, and tool call. The Langfuse SDK's default span filter forwards
`openinference` spans.

The Langfuse stack (web, worker, Postgres, ClickHouse, Redis, MinIO) runs rootless under Podman.
`docker-compose.override.yml`:

- binds every port to `127.0.0.1` (upstream exposes 3000 and 9090 on all interfaces);
- moves Postgres to host port 5433 (5432 is used by another project);
- pins the Compose project name to `langfuse`.

Secrets live in `langfuse-stack/.env` (random passwords, `TELEMETRY_ENABLED=false`, and
`LANGFUSE_INIT_*` for a headless first run that creates the user, project, and API keys). The
client keys live in `.env`. Both are git-ignored.

The SDK is v5 while the course targets v3: `LANGFUSE_HOST` is deprecated in favor of
`LANGFUSE_BASE_URL`, and the server's legacy `/api/public/traces` endpoint is gone (use
`/api/public/v2/observations`).

Unit 2.2's `components.py trace` keeps the course's
`set_global_handler("arize_phoenix", endpoint=...)`, pointed at a local Phoenix instead of
LlamaTrace. The handler (`llama-index-callbacks-arize-phoenix`) installs
`LlamaIndexInstrumentor` with an OTLP/HTTP exporter, so a query shows up as one trace: query
engine, retriever, embedding, tree-summarize synthesis, and the Ollama calls (11 spans).
Phoenix runs as a single container with SQLite in a named volume. Since v21 it enables
authentication by default and would answer `401`. `PHOENIX_ENABLE_AUTH=false` turns that off,
which is acceptable because its ports are bound to `127.0.0.1`. `PHOENIX_TELEMETRY_ENABLED=false`
matches the Langfuse setup.

Both stacks rely on `podman compose` reaching Podman's socket. The Compose plugin follows
`DOCKER_HOST`, so that variable must not point at Docker globally (see README, Podman setup).

## Deviations from the course

| Course | Here | Why |
|---|---|---|
| `InferenceClientModel()` (HF serverless API) | `ollama_model()` | Free, local |
| `login()`, `push_to_hub`, `from_hub` | Skipped | Need an HF account; `from_hub(trust_remote_code=True)` runs third-party code |
| `load_tool("m-ric/text-to-image")` | Skipped | Calls the paid HF Inference API |
| LangChain `load_tools(["serpapi"])` | `load_tools(["ddg-search"])` | SerpAPI needs an account and key |
| `from langchain.agents import load_tools` | `from langchain_community.agent_toolkits.load_tools import load_tools` | Moved in LangChain 1.x |
| Langfuse Cloud | Self-hosted Langfuse on Podman | Local, no account |
| `uvx pubmedmcp@0.1.3` | `uvx --with "mcp<2" pubmedmcp@0.1.3` | See pins below |
| `GoogleSearchTool("serper")` | `DuckDuckGoSearchTool()` | Serper needs a key |
| Qwen2.5-Coder-32B / DeepSeek-R1 on Together, gpt-4o | `qwen3-16k` for every agent | Free, local |
| gpt-4o vision check of the map image | Text check: map file exists and steps used `px.scatter_map` | No OpenAI key; a local vision model would swap with qwen3 on a 6 GB GPU |
| `fig.write_image("saved_map.png")`, `fig.show()` | `fig.write_html("saved_map.html")` | PNG export needs kaleido + Chrome; `show()` opens a browser tab outside notebooks |
| Final-answer check `(final_answer, agent_memory)` | `(final_answer, agent_memory, agent=None)` | smolagents 1.26 also passes `agent=` |
| `additional_authorized_imports=["plotly", ...]` | `"plotly.*"`, `"_plotly_utils.*"` | `"plotly"` alone blocks `import plotly.express`; `px.colors.sequential` resolves to a `_plotly_utils` module |
| Multi-agent `max_steps` 15 (manager) and 10 (web agent) | 8 and 5 | Run time on local hardware |
| Vision agents on gpt-4o | `qwen3-vl-16k` | Free, local; qwen3 has no vision |
| helium + Selenium (`from helium import *`, `driver`) | Playwright: the agent gets a live `page`, and the three tools are rewritten for it | Preferred here. Playwright can attach to the installed Chrome Flatpak over CDP, which Selenium can't drive |
| `helium_instructions` (never defined on the page) | smolagents' `vision_web_browser.py` version, translated to Playwright | The page's code doesn't run without them |
| Chrome started by helium | `flatpak run com.google.Chrome --remote-debugging-port=9222` with a throwaway profile, then `connect_over_cdp` | Uses the installed Google Chrome; the profile keeps the agent away from yours |
| Default executor timeout | `executor_kwargs={"timeout_seconds": None}` | smolagents runs code in a worker thread to enforce the timeout, and Playwright's sync API fails across threads |
| Course `save_screenshot` (`agent.logs`) | smolagents' version (`agent.memory.steps`) | `agent.logs` is gone in smolagents 1.x, and the course version mixes up `step_log`/`step_logs` |
| Browser agent `max_steps=20` | 10 | Run time on local hardware |
| `llama-index-llms-huggingface-api`, `HuggingFaceInferenceAPI(token=hf_token)` | `llama-index-llms-ollama`, `ollama_llm()` | Free, local, no HF token |
| `max_tokens=100` | `additional_kwargs={"num_predict": 100}` | Ollama's name for the same limit |
| `HuggingFaceEmbedding("BAAI/bge-small-en-v1.5")` | `FastEmbedEmbedding` with the same model | ONNX on the CPU instead of PyTorch (several GB). `llama-index-embeddings-fastembed` doesn't declare `fastembed`, so it's a direct dependency |
| LlamaTrace (`PHOENIX_API_KEY`, `llamatrace.com`) | Local Phoenix in Podman, `endpoint="http://localhost:6006/v1/traces"` | No account; same handler code |
| `./data`, `./alfred_chroma_db` | `.cache/llamaindex/data`, `.cache/llamaindex/alfred_chroma_db` | Kept out of git; needs `SimpleDirectoryReader(exclude_hidden=False)`, since `.cache` is a hidden path |
| Ingest appends to the Chroma collection | `ingest` recreates the collection | Re-running would otherwise store every node twice |
| `nest_asyncio.apply()`, top-level `await pipeline.arun(...)` | `asyncio.run(pipeline.arun(...))` | A script has no running event loop |
| `GmailToolSpec` tools | Listed only (as in the notebook) | Calling them needs Google OAuth credentials |
| `agent.run(..., ctx=ctx)` twice to remember the name | Also `memory=ChatMemoryBuffer` shared across both runs | llama-index-workflows 2.26.1 rebuilds a reused Context from its serialized state and skips the `memory` key, so the second run starts with empty memory |
| Agents with the course model (no thinking) | `agents.py` agents use qwen3 with thinking on | With thinking off, Ollama dropped the RAG agent's tool call and returned an empty reply |
| `BasicMCPClient("http://127.0.0.1:8000/sse")` + `get_agent(...)` | `BasicMCPClient("uvx", args=[... "pubmedmcp@0.1.3"])`, tools listed | The page assumes a running server and uses `get_agent` before the agents lesson defines it; reuses Unit 2.1's PubMed server over stdio |

## Dependency pins

These work around incompatible releases; recheck them when upgrading.

| Pin | Reason |
|---|---|
| `mcp<2` | smolagents' MCP support goes through `mcpadapt` (0.1.20), which imports `streamablehttp_client` and `mcp.client.websocket`, both removed in `mcp` 2.x. The `pubmedmcp` server also needs the 1.x `FastMCP` API, hence `--with "mcp<2"` for its uvx environment. |
| `gradio-client<2` | smolagents 1.26 `Tool.from_space` passes `hf_token=`, which `gradio_client` 2.x removed. |
| `mypy-extensions` | `langchain-community` 0.4.2 imports it without declaring it. |
| No `litellm` | LiteLLM imports `mcp` 2.x whenever a request includes tools, which conflicts with `mcp<2`. Ollama's OpenAI endpoint replaces it. |

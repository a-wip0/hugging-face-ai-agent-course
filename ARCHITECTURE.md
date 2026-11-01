# Architecture

How this repo runs the course locally, and where and why it deviates from the course code.

## Overview

```
unit1_intro/*.py ── InferenceClient ─────────────┐
                                                 ├──► Ollama  localhost:11434/v1
unit2_1_smolagents/*.py ── ollama_model() ───────┘    (qwen3:8b, qwen3-8k)
    │
    ├── tools ──► DuckDuckGo search, web pages        (internet)
    │         ──► HF Space FLUX.1-schnell             (internet, anonymous quota)
    │         ──► pubmedmcp MCP server via uvx ──► PubMed API
    │
    └── telemetry.py ── OpenTelemetry ──► Langfuse  localhost:3000
                                          (Podman: web, worker, Postgres,
                                           ClickHouse, Redis, MinIO)
```

## Layout

| Path | Purpose |
|---|---|
| `unit1_intro/` | Unit 1 lessons; call Ollama directly with `InferenceClient` |
| `unit2_1_smolagents/` | Unit 2.1 lessons; one script per lesson, named after the lesson URL |
| `unit2_1_smolagents/ollama_model.py` | Shared model factory that replaces the course's `InferenceClientModel()` |
| `ollama-models/qwen3-8k.Modelfile` | `qwen3:8b` with `num_ctx 8192` |
| `langfuse-stack/` | Upstream Langfuse `docker-compose.yml` (unmodified) + local override |

Conventions: unit folders are `unit<N>_<topic>`, each with an `__init__.py`; scripts with several
examples dispatch on `sys.argv[1]` through an `EXAMPLES` dict. Folders that aren't Python packages
use hyphens (`langfuse-stack`, `ollama-models`) so they can't shadow an importable package; for
example, a `langfuse/` folder made ruff treat the `langfuse` SDK as first-party.

## Model access

All lessons use Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`).

- **Unit 1** uses `huggingface_hub.InferenceClient(base_url=...)` with `qwen3:8b`, as close to the
  course code as possible. `tutorial.py` reimplements the tutorial without smolagents: a loop over
  Ollama's native tool calling, with tools written as plain functions plus JSON schemas.
- **Unit 2.1** uses smolagents' `OpenAIServerModel` with `qwen3-8k`. The `/v1` endpoint can't set
  `num_ctx` per request and Ollama's default context is too small for smolagents' system prompt
  plus step history (2–5k tokens per call), so the context size lives in the Modelfile instead.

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

## Dependency pins

These work around incompatible releases; recheck them when upgrading.

| Pin | Reason |
|---|---|
| `mcp<2` | smolagents' MCP support goes through `mcpadapt` (0.1.20), which imports `streamablehttp_client` and `mcp.client.websocket`, both removed in `mcp` 2.x. The `pubmedmcp` server also needs the 1.x `FastMCP` API, hence `--with "mcp<2"` for its uvx environment. |
| `gradio-client<2` | smolagents 1.26 `Tool.from_space` passes `hf_token=`, which `gradio_client` 2.x removed. |
| `mypy-extensions` | `langchain-community` 0.4.2 imports it without declaring it. |
| No `litellm` | LiteLLM imports `mcp` 2.x whenever a request includes tools, which conflicts with `mcp<2`. Ollama's OpenAI endpoint replaces it. |

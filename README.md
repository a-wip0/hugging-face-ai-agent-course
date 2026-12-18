# Hugging Face AI Agents Course, run locally

My exercises for the [Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course),
ported to run for free on a local machine: models come from [Ollama](https://ollama.com) instead of
the Hugging Face Inference API, and tracing goes to a self-hosted Langfuse instead of Langfuse Cloud.
No Hugging Face token, paid credits, or cloud accounts are needed.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the pieces fit together and why things deviate from the course.

## Progress

| Unit | Folder | Lessons |
|---|---|---|
| 1. Introduction to Agents | `unit1_intro/` | [Dummy Agent Library](https://huggingface.co/learn/agents-course/en/unit1/dummy-agent-library), [Tutorial](https://huggingface.co/learn/agents-course/en/unit1/tutorial) |
| 2.1 smolagents | `unit2_1_smolagents/` | [Code Agents](https://huggingface.co/learn/agents-course/en/unit2/smolagents/code_agents), [Tool Calling Agents](https://huggingface.co/learn/agents-course/en/unit2/smolagents/tool_calling_agents), [Tools](https://huggingface.co/learn/agents-course/en/unit2/smolagents/tools), [Retrieval Agents](https://huggingface.co/learn/agents-course/en/unit2/smolagents/retrieval_agents), [Multi-Agent Systems](https://huggingface.co/learn/agents-course/en/unit2/smolagents/multi_agent_systems), [Vision Agents](https://huggingface.co/learn/agents-course/en/unit2/smolagents/vision_agents) |
| 2.2 LlamaIndex | `unit2_2_llamaindex/` | [LlamaHub](https://huggingface.co/learn/agents-course/en/unit2/llama-index/llama-hub), [Components](https://huggingface.co/learn/agents-course/en/unit2/llama-index/components), [Tools](https://huggingface.co/learn/agents-course/en/unit2/llama-index/tools), [Agents](https://huggingface.co/learn/agents-course/en/unit2/llama-index/agents) |
| 2.3 LangGraph | — | not started |

## Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) running on `localhost:11434`
- [Podman](https://podman.io) with the Docker Compose plugin (only for tracing: Langfuse, Phoenix)

## Setup

```bash
uv sync

# Models
ollama pull qwen3:8b
ollama create qwen3-8k -f ollama-models/qwen3-8k.Modelfile    # qwen3:8b with an 8192-token context
ollama create qwen3-16k -f ollama-models/qwen3-16k.Modelfile  # 16384 tokens, for multi_agent_systems.py
ollama pull qwen3-vl:8b-instruct                               # vision model, for vision_agents.py
ollama create qwen3-vl-16k -f ollama-models/qwen3-vl-16k.Modelfile
```

`vision_agents.py browser` drives the Google Chrome Flatpak (`flatpak install flathub
com.google.Chrome`) with Playwright, using a throwaway profile in
`~/.var/app/com.google.Chrome/data/agents-course-profile`. No `playwright install` is needed.

## Running

Each lesson is one script. Scripts with several examples take the example name as an argument.

```bash
# Unit 1
uv run unit1_intro/dummy_agent_library.py
uv run unit1_intro/tutorial.py

# Unit 2.1
uv run unit2_1_smolagents/code_agents.py {search,menu,schedule,alfred}
uv run unit2_1_smolagents/tool_calling_agents.py
uv run unit2_1_smolagents/tools.py {decorator,subclass,space,langchain,mcp}
uv run unit2_1_smolagents/retrieval_agents.py {search,knowledge_base}
uv run unit2_1_smolagents/multi_agent_systems.py {tool,baseline,planning,multi_agent}  # see its docstring: multi_agent hasn't completed locally
uv run unit2_1_smolagents/vision_agents.py {images,browser}   # browser opens a Chrome window
uv run --env-file .env unit2_1_smolagents/telemetry.py   # needs Langfuse, see below

# Unit 2.2
uv run unit2_2_llamaindex/llama_hub.py
uv run unit2_2_llamaindex/components.py {ingest,query,trace}  # ingest first; trace needs Phoenix, see below
uv run unit2_2_llamaindex/tools.py {function,query_engine,toolspec,mcp}  # query_engine needs components.py ingest
uv run unit2_2_llamaindex/agents.py {math,memory,rag,multi_agent}        # rag, multi_agent need components.py ingest
```

Expect 20–60 seconds per agent step with `qwen3:8b` on a laptop.

## Langfuse (optional, for `telemetry.py`)

The stack runs under Podman (see [Podman setup](#podman-setup)).

```bash
cd langfuse-stack
podman compose up -d    # start
podman compose stop     # stop
```

Two git-ignored files hold the secrets:

- `langfuse-stack/.env`: database/storage passwords and the first-run login, project, and API keys
  (`LANGFUSE_INIT_*`). Compose reads it automatically.
- `.env`: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL=http://localhost:3000`
  for the Python client.

The UI is at <http://localhost:3000>; log in with `LANGFUSE_INIT_USER_EMAIL` and
`LANGFUSE_INIT_USER_PASSWORD` from `langfuse-stack/.env`.

## Phoenix (optional, for `components.py trace`)

[Arize Phoenix](https://arize.com/docs/phoenix) is the self-hosted version of the course's
LlamaTrace. One container, data in a named volume, no secrets: authentication and telemetry are
off, and the ports are bound to `127.0.0.1`.

```bash
cd phoenix-stack
podman compose up -d    # start; UI and OTLP endpoint at http://localhost:6006
podman compose stop     # stop
```

## Podman setup

`podman compose` hands off to the Docker Compose plugin, which talks to whatever `DOCKER_HOST`
names. So `DOCKER_HOST` must not be set globally to Docker's socket; when it's unset, Podman
points the plugin at its own socket.

```bash
systemctl --user enable --now podman.socket
unset DOCKER_HOST          # and remove any `export DOCKER_HOST=...` from your shell profile
docker context use default # keeps the docker CLI on /var/run/docker.sock for Docker projects
```

## Troubleshooting

- **Agents are very slow, and `ollama ps` shows `100% CPU`**: Ollama looks for the GPU when it starts,
  and at boot it can start before the NVIDIA devices exist. Check with
  `sudo journalctl -u ollama -b | grep 'inference compute'` (`library=cpu` means it missed the GPU),
  then fix it with `sudo systemctl restart ollama`.
- **Web search fails with "Connection refused" to `*.duckduckgo.com`**: some ISPs block DuckDuckGo at
  the DNS level (it resolves to a fake IP). Browser "secure DNS" only covers the browser; the system
  resolver needs DNS-over-TLS too (e.g. systemd-resolved with Cloudflare). When search fails, the
  agent answers from memory without saying so.
- **`429 Too Many Requests` from `upload.wikimedia.org`**: Wikimedia throttles scripted downloads on
  and off. `vision_agents.py` retries and then caches the images in `.cache/vision_agents/`, so
  only the first run downloads them.
- **`podman compose` starts containers in Docker, or can't find them**: `DOCKER_HOST` points at
  Docker. See [Podman setup](#podman-setup).
- **Phoenix answers `401 Unauthorized` to `/v1/traces`**: Phoenix 21+ enables auth by default;
  `phoenix-stack/docker-compose.yml` sets `PHOENIX_ENABLE_AUTH=false`. Recreate the container
  with `podman compose up -d` after changing it.
- **Docker Hub `toomanyrequests` when pulling Langfuse images**: anonymous pull limit. Wait, log in,
  or copy an image that's already in Docker with `docker save <image> | podman load`.

## Development

```bash
uv run ruff check --fix
uv run ruff format
```

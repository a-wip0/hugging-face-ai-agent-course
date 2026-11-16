"""Shared local LLM for Unit 2.2; replaces the course's `HuggingFaceInferenceAPI`."""

from llama_index.llms.ollama import Ollama

OLLAMA_MODEL_ID = "qwen3:8b"
# Ollama's native API takes the context size per request, so no Modelfile is needed here.
CONTEXT_WINDOW = 8192
# Generous, since part of a model can run on the CPU on a small GPU.
REQUEST_TIMEOUT_S = 300.0


def ollama_llm(model: str = OLLAMA_MODEL_ID, **kwargs: object) -> Ollama:
    """Return a LlamaIndex LLM backed by the local Ollama server, with qwen3's thinking off.

    Extra keyword arguments go to `Ollama`, e.g. `temperature` or
    `additional_kwargs={"num_predict": 100}`.
    """
    kwargs.setdefault("thinking", False)
    return Ollama(
        model=model,
        context_window=CONTEXT_WINDOW,
        request_timeout=REQUEST_TIMEOUT_S,
        **kwargs,
    )

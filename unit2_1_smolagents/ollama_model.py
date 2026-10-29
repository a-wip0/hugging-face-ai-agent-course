"""Shared local model for Unit 2.1; replaces the course's `InferenceClientModel()`."""

from smolagents import LiteLLMModel

OLLAMA_MODEL_ID = "ollama_chat/qwen3:8b"
OLLAMA_API_BASE = "http://localhost:11434"


def ollama_model() -> LiteLLMModel:
    """Return a smolagents model backed by the local Ollama server."""
    return LiteLLMModel(
        model_id=OLLAMA_MODEL_ID,
        api_base=OLLAMA_API_BASE,
        # Ollama defaults to a 2048-token context, too small for smolagents' system prompt.
        num_ctx=8192,
    )

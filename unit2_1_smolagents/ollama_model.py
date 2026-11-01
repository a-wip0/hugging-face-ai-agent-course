"""Shared local model for Unit 2.1; replaces the course's `InferenceClientModel()`."""

from smolagents import OpenAIServerModel

# Built from ollama-models/qwen3-8k.Modelfile: qwen3:8b with an 8192-token context, since
# Ollama's OpenAI-compatible endpoint can't set num_ctx per request.
OLLAMA_MODEL_ID = "qwen3-8k"
OLLAMA_API_BASE = "http://localhost:11434/v1"


def ollama_model() -> OpenAIServerModel:
    """Return a smolagents model backed by the local Ollama server."""
    # Ollama ignores the API key, but the OpenAI client requires one.
    return OpenAIServerModel(model_id=OLLAMA_MODEL_ID, api_base=OLLAMA_API_BASE, api_key="ollama")

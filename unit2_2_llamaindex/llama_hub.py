"""Unit 2.2 "Introduction to the LlamaHub", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/llama-index/llama-hub

Changes from the course page:
- `llama-index-llms-ollama` replaces `llama-index-llms-huggingface-api`: the same LlamaHub
  `llama-index-{component-type}-{framework-name}` pattern, but local and without an HF token
  (so no `.env` / `load_dotenv` either).
- Qwen2.5-Coder-32B on the HF Inference API is replaced by local qwen3:8b with thinking off, so
  the 100-token limit goes to the answer rather than to hidden reasoning.
- `max_tokens=100` becomes Ollama's `num_predict`; Ollama has no `max_tokens` option.
- `llama-index-embeddings-huggingface` is not installed yet: this lesson doesn't use it.

Usage: uv run unit2_2_llamaindex/llama_hub.py
"""

from ollama_llm import ollama_llm

llm = ollama_llm(temperature=0.7, additional_kwargs={"num_predict": 100})

response = llm.complete("Hello, how are you?")
print(response)  # noqa: T201

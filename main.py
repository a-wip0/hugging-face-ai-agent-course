from huggingface_hub import InferenceClient

# Local Ollama server via its OpenAI-compatible endpoint; no HF token or credits needed.
client = InferenceClient(base_url="http://localhost:11434/v1")

output = client.chat.completions.create(
    model="qwen3:8b",
    messages=[
        {"role": "user", "content": "The capital of France is"},
    ],
    stream=False,
    max_tokens=1024,
    # Ollama's equivalent of the course's {'thinking': {'type': 'disabled'}}.
    extra_body={"reasoning_effort": "none"},
)
print(output.choices[0].message.content)

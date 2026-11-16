"""Unit 2.2 "What are components in LlamaIndex?", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/llama-index/components
(code from the lesson's notebook, which indexes the dvilasuero/finepersonas-v0.1-tiny dataset)

Changes from the course page:
- `FastEmbedEmbedding` (ONNX, CPU) replaces `HuggingFaceEmbedding` with the same model,
  BAAI/bge-small-en-v1.5. That avoids PyTorch, a download of several GB.
- Qwen2.5-Coder-32B on the HF Inference API is replaced by local qwen3:8b (`ollama_llm()`).
- Tracing goes to a local Arize Phoenix (phoenix-stack/, Podman) instead of LlamaTrace,
  so there's no account or `PHOENIX_API_KEY`.
- No `login()`: the dataset is public.
- The persona files, the Chroma database, and the embedding model live under .cache/
  (git-ignored) instead of ./data and ./alfred_chroma_db.
- `ingest` recreates the Chroma collection on each run. The notebook appends, so running it
  twice would store every node twice.
- A script has no running event loop, so `pipeline.arun` runs under `asyncio.run` and
  `nest_asyncio` isn't needed.

Usage: uv run unit2_2_llamaindex/components.py {ingest,query,trace}
Run `ingest` first; `trace` needs Phoenix (cd phoenix-stack && podman compose up -d).
"""

import asyncio
import sys
from pathlib import Path

import chromadb
import llama_index.core
from datasets import load_dataset
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.evaluation import FaithfulnessEvaluator
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from ollama_llm import ollama_llm

CACHE = Path(".cache/llamaindex")
DATA_DIR = CACHE / "data"
CHROMA_DIR = CACHE / "alfred_chroma_db"
FASTEMBED_CACHE = Path(".cache/fastembed")
COLLECTION = "alfred"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DOCUMENTS_TO_INDEX = 10  # As in the notebook: only the first 10 personas
PHOENIX_ENDPOINT = "http://localhost:6006/v1/traces"


def embed_model() -> FastEmbedEmbedding:
    """Return the lesson's embedding model, run locally with FastEmbed."""
    return FastEmbedEmbedding(model_name=EMBED_MODEL, cache_dir=str(FASTEMBED_CACHE))


def download_personas() -> None:
    """Write each persona of the dataset to its own text file, as the notebook does."""
    dataset = load_dataset(path="dvilasuero/finepersonas-v0.1-tiny", split="train")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for i, persona in enumerate(dataset):
        (DATA_DIR / f"persona_{i}.txt").write_text(persona["persona"])


def ingest() -> object:
    """Load the personas, split and embed them, and store the nodes in Chroma."""
    download_personas()
    # exclude_hidden=False: the reader skips hidden paths by default, and .cache/ is one.
    reader = SimpleDirectoryReader(input_dir=str(DATA_DIR), exclude_hidden=False)
    documents = reader.load_data()
    print(f"Loaded {len(documents)} documents")  # noqa: T201

    # First without a vector store, to show the nodes the pipeline produces
    pipeline = IngestionPipeline(transformations=[SentenceSplitter(), embed_model()])
    nodes = asyncio.run(pipeline.arun(documents=documents[:DOCUMENTS_TO_INDEX]))
    print(f"Node 0: {nodes[0].text!r}, embedding of {len(nodes[0].embedding)} floats")  # noqa: T201

    # Then the same pipeline writing into Chroma
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION)
    chroma_collection = db.get_or_create_collection(name=COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(), embed_model()],
        vector_store=vector_store,
    )
    nodes = asyncio.run(pipeline.arun(documents=documents[:DOCUMENTS_TO_INDEX]))
    return f"Stored {len(nodes)} nodes in {CHROMA_DIR}"


def query_engine():  # noqa: ANN201 - a LlamaIndex BaseQueryEngine
    """Build a query engine over the stored Chroma index."""
    if not CHROMA_DIR.exists():
        sys.exit("No index yet: run `ingest` first.")
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    vector_store = ChromaVectorStore(chroma_collection=db.get_or_create_collection(COLLECTION))
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model())
    return index.as_query_engine(llm=ollama_llm(), response_mode="tree_summarize")


def query() -> object:
    """Answer from the index, then check that the answer is supported by what was retrieved."""
    response = query_engine().query(
        "Respond using a persona that describes author and travel experiences?",
    )
    print(f"Response: {response}")  # noqa: T201

    evaluator = FaithfulnessEvaluator(llm=ollama_llm())
    eval_result = evaluator.evaluate_response(response=response)
    return f"Faithful: {eval_result.passing} (feedback: {eval_result.feedback})"


def trace() -> object:
    """Send the query's spans to the local Phoenix."""
    llama_index.core.set_global_handler("arize_phoenix", endpoint=PHOENIX_ENDPOINT)
    response = query_engine().query(
        "What is the name of the someone that is interested in AI and techhnology?",
    )
    return f"{response}\n\nTrace: http://localhost:6006 (project 'default')"


EXAMPLES = {
    "ingest": ingest,
    "query": query,
    "trace": trace,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

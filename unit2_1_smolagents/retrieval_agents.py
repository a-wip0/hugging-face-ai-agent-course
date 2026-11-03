"""Unit 2.1 "Building Agentic RAG Systems", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/smolagents/retrieval_agents

Usage: uv run unit2_1_smolagents/retrieval_agents.py {search,knowledge_base}
"""

import sys

from langchain_community.docstore.document import Document
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama_model import ollama_model
from smolagents import CodeAgent, DuckDuckGoSearchTool, Tool


class PartyPlanningRetrieverTool(Tool):
    """Keyword (BM25) retrieval over a small party-planning knowledge base."""

    name = "party_planning_retriever"
    description = (
        "Uses semantic search to retrieve relevant party planning ideas "
        "for Alfred's superhero-themed party at Wayne Manor."
    )
    inputs = {  # noqa: RUF012 - smolagents expects a plain class attribute
        "query": {
            "type": "string",
            "description": (
                "The query to perform. "
                "This should be a query related to party planning or superhero themes."
            ),
        },
    }
    output_type = "string"

    def __init__(self, docs: list[Document], **kwargs: object) -> None:
        """Index `docs` for retrieval."""
        super().__init__(**kwargs)
        self.retriever = BM25Retriever.from_documents(docs, k=5)  # Retrieve the top 5 documents

    def forward(self, query: str) -> str:
        """Return the top matching ideas for `query`."""
        assert isinstance(query, str), "Your search query must be a string"  # noqa: S101
        docs = self.retriever.invoke(query)
        return "\nRetrieved ideas:\n" + "".join(
            f"\n\n===== Idea {i} =====\n" + doc.page_content for i, doc in enumerate(docs)
        )


# Simulate a knowledge base about party planning
PARTY_IDEAS = [
    {
        "text": (
            "A superhero-themed masquerade ball with luxury decor, "
            "including gold accents and velvet curtains."
        ),
        "source": "Party Ideas 1",
    },
    {
        "text": (
            "Hire a professional DJ who can play themed music for superheroes "
            "like Batman and Wonder Woman."
        ),
        "source": "Entertainment Ideas",
    },
    {
        "text": (
            "For catering, serve dishes named after superheroes, "
            "like 'The Hulk's Green Smoothie' and 'Iron Man's Power Steak.'"
        ),
        "source": "Catering Ideas",
    },
    {
        "text": (
            "Decorate with iconic superhero logos and projections of Gotham "
            "and other superhero cities around the venue."
        ),
        "source": "Decoration Ideas",
    },
    {
        "text": (
            "Interactive experiences with VR where guests can engage in superhero simulations "
            "or compete in themed games."
        ),
        "source": "Entertainment Ideas",
    },
]


def search() -> object:
    """Retrieve from the web with DuckDuckGo."""
    agent = CodeAgent(model=ollama_model(), tools=[DuckDuckGoSearchTool()])
    return agent.run(
        "Search for luxury superhero-themed party ideas, "
        "including decorations, entertainment, and catering.",
    )


def knowledge_base() -> object:
    """Retrieve from a local knowledge base with a custom BM25 tool."""
    source_docs = [
        Document(page_content=doc["text"], metadata={"source": doc["source"]})
        for doc in PARTY_IDEAS
    ]
    # Split the documents into smaller chunks for more efficient search
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True,
        strip_whitespace=True,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    docs_processed = text_splitter.split_documents(source_docs)

    agent = CodeAgent(tools=[PartyPlanningRetrieverTool(docs_processed)], model=ollama_model())
    return agent.run(
        "Find ideas for a luxury superhero-themed party, "
        "including entertainment, catering, and decoration options.",
    )


EXAMPLES = {"search": search, "knowledge_base": knowledge_base}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

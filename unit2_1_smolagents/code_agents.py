"""Unit 2.1 "Building Agents That Use Code", ported to local Ollama.

Skipped from the course page: `login()`, `push_to_hub`/`from_hub` (need an HF account),
and Langfuse telemetry (optional).

Usage: uv run unit2_1_smolagents/code_agents.py {search,menu,schedule,alfred}
"""

import sys

from ollama_model import ollama_model
from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    FinalAnswerTool,
    Tool,
    VisitWebpageTool,
    tool,
)


@tool
def suggest_menu(occasion: str) -> str:
    """Suggest a menu based on the occasion.

    Args:
        occasion: The type of occasion for the party. Allowed values are:
            "casual", "formal", "superhero", "custom".

    """
    menus = {
        "casual": "Pizza, snacks, and drinks.",
        "formal": "3-course dinner with wine and dessert.",
        "superhero": "Buffet with high-energy and healthy food.",
    }
    return menus.get(occasion, "Custom menu for the butler.")


@tool
def catering_service_tool(query: str) -> str:  # noqa: ARG001 - the course's tool ignores the query
    """Return the highest-rated catering service in Gotham City.

    Args:
        query: A search term for finding catering services.

    """
    services = {
        "Gotham Catering Co.": 4.9,
        "Wayne Manor Catering": 4.8,
        "Gotham City Events": 4.7,
    }
    return max(services, key=lambda name: services[name])


class SuperheroPartyThemeTool(Tool):
    """Suggest superhero-themed party ideas for a category."""

    name = "superhero_party_theme_generator"
    description = """
    This tool suggests creative superhero-themed party ideas based on a category.
    It returns a unique party theme idea."""
    inputs = {  # noqa: RUF012 - smolagents expects a plain class attribute
        "category": {
            "type": "string",
            "description": (
                "The type of superhero party "
                "(e.g., 'classic heroes', 'villain masquerade', 'futuristic Gotham')."
            ),
        },
    }
    output_type = "string"

    def forward(self, category: str) -> str:
        """Return the theme for `category`."""
        themes = {
            "classic heroes": (
                "Justice League Gala: Guests come dressed as their favorite DC heroes "
                "with themed cocktails like 'The Kryptonite Punch'."
            ),
            "villain masquerade": (
                "Gotham Rogues' Ball: A mysterious masquerade where guests dress as "
                "classic Batman villains."
            ),
            "futuristic gotham": (
                "Neo-Gotham Night: A cyberpunk-style party inspired by Batman Beyond, "
                "with neon decorations and futuristic gadgets."
            ),
        }
        return themes.get(
            category.lower(),
            "Themed party idea not found. "
            "Try 'classic heroes', 'villain masquerade', or 'futuristic Gotham'.",
        )


def search() -> object:
    """Web search with DuckDuckGo."""
    agent = CodeAgent(tools=[DuckDuckGoSearchTool()], model=ollama_model())
    return agent.run(
        "Search for the best music recommendations for a party at the Wayne's mansion.",
    )


def menu() -> object:
    """Plan a menu with a custom `@tool` function."""
    agent = CodeAgent(tools=[suggest_menu], model=ollama_model())
    return agent.run("Prepare a formal menu for the party.")


def schedule() -> object:
    """Let the generated code import `datetime`."""
    agent = CodeAgent(tools=[], model=ollama_model(), additional_authorized_imports=["datetime"])
    return agent.run(
        """
        Alfred needs to prepare for the party. Here are the tasks:
        1. Prepare the drinks - 30 minutes
        2. Decorate the mansion - 60 minutes
        3. Set up the menu - 45 minutes
        4. Prepare the music and playlist - 45 minutes

        If we start right now, at what time will the party be ready?
        """,
    )


def alfred() -> object:
    """Full Alfred agent with every tool from the lesson."""
    agent = CodeAgent(
        tools=[
            DuckDuckGoSearchTool(),
            VisitWebpageTool(),
            suggest_menu,
            catering_service_tool,
            SuperheroPartyThemeTool(),
            FinalAnswerTool(),
        ],
        model=ollama_model(),
        max_steps=10,
        verbosity_level=2,
    )
    return agent.run(
        "Give me the best playlist for a party at the Wayne's mansion. "
        "The party idea is a 'villain masquerade' theme",
    )


EXAMPLES = {"search": search, "menu": menu, "schedule": schedule, "alfred": alfred}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    EXAMPLES[sys.argv[1]]()

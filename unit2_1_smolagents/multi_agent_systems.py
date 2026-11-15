"""Unit 2.1 "Multi-Agent Systems", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/smolagents/multi_agent_systems

Changes from the course page:
- DuckDuckGo search instead of `GoogleSearchTool("serper")` (needs a Serper key).
- Every model (Qwen2.5-Coder-32B and DeepSeek-R1 on Together, gpt-4o) is local qwen3-16k.
- Web pages are capped at 6000 characters so a few visits fit in the 16k context.
- The final-answer check is text-only instead of gpt-4o looking at the image: it checks that
  the map file exists and that the agent used `px.scatter_map`.
- The map is saved as interactive HTML (`saved_map.html`); PNG export needs kaleido + Chrome.
  The plotting example drops `fig.show()`, which outside a notebook opens a browser tab.
- For speed, thinking is off and the multi-agent run allows 8 manager steps and 5 web agent
  steps per delegated task (the course allows 15 and 10).

Status on local hardware (qwen3:8b, RTX 3060 6 GB): `tool` works. `multi_agent` has not produced a
map: one run spent its 8 steps on plotting errors (fixed since), the next stalled inside
`web_agent` on step 1 for 45 minutes. `baseline` and `planning` were not run.

Usage: uv run unit2_1_smolagents/multi_agent_systems.py {tool,baseline,planning,multi_agent}
"""

import math
import sys
from pathlib import Path

from ollama_model import ollama_model
from smolagents import (
    AgentMemory,
    CodeAgent,
    DuckDuckGoSearchTool,
    OpenAIServerModel,
    VisitWebpageTool,
    tool,
)

MODEL_ID = "qwen3-16k"  # Built from ollama-models/qwen3-16k.Modelfile
MAP_FILE = Path("saved_map.html")
PAGE_MAX_CHARS = 6000


@tool
def calculate_cargo_travel_time(
    origin_coords: tuple[float, float],
    destination_coords: tuple[float, float],
    cruising_speed_kmh: float | None = 750.0,  # Average speed for cargo planes
) -> float:
    """Calculate the travel time for a cargo plane between two points on Earth using great-circle distance.

    Args:
        origin_coords: Tuple of (latitude, longitude) for the starting point
        destination_coords: Tuple of (latitude, longitude) for the destination
        cruising_speed_kmh: Optional cruising speed in km/h (defaults to 750 km/h for typical cargo planes)

    Returns:
        float: The estimated travel time in hours

    Example:
        >>> # Chicago (41.8781° N, 87.6298° W) to Sydney (33.8688° S, 151.2093° E)
        >>> result = calculate_cargo_travel_time((41.8781, -87.6298), (-33.8688, 151.2093))

    """  # noqa: E501 - smolagents sends this docstring to the model as the tool description
    lat1, lon1 = map(math.radians, origin_coords)
    lat2, lon2 = map(math.radians, destination_coords)

    earth_radius_km = 6371.0

    # Calculate great-circle distance using the haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    distance = earth_radius_km * 2 * math.asin(math.sqrt(a))

    # Add 10% to account for non-direct routes and air traffic controls
    actual_distance = distance * 1.1

    # Add 1 hour for takeoff and landing procedures
    flight_time = (actual_distance / (cruising_speed_kmh or 750.0)) + 1.0
    return round(flight_time, 2)


TASK = """Find all Batman filming locations in the world, calculate the time to transfer via cargo plane to here (we're in Gotham, 40.7128° N, 74.0060° W), and return them to me as a pandas dataframe.
Also give me some supercar factories with the same cargo plane transfer time."""  # noqa: E501


def local_model() -> OpenAIServerModel:
    """Return the lesson's model with thinking off, which spends far fewer tokens per step."""
    return ollama_model(MODEL_ID, reasoning_effort="none")


def web_tools() -> list:
    """Return the search, page-visit, and travel-time tools shared by the web agents."""
    return [
        DuckDuckGoSearchTool(),
        VisitWebpageTool(max_output_length=PAGE_MAX_CHARS),
        calculate_cargo_travel_time,
    ]


def tool_only() -> object:
    """Call the travel-time tool directly, without a model (Chicago to Sydney)."""
    return calculate_cargo_travel_time((41.8781, -87.6298), (-33.8688, 151.2093))


def baseline() -> object:
    """Run a single agent with web tools on the task."""
    agent = CodeAgent(
        model=local_model(),
        tools=web_tools(),
        additional_authorized_imports=["pandas"],
        max_steps=20,
    )
    return agent.run(TASK)


def planning() -> object:
    """Run the same agent with a planning step every 4 steps."""
    agent = CodeAgent(
        model=local_model(),
        tools=web_tools(),
        additional_authorized_imports=["pandas"],
        max_steps=20,
        planning_interval=4,
    )
    return agent.run(f"""
You're an expert analyst. You make comprehensive reports after visiting many websites.
Don't hesitate to search for many queries at once in a for loop.
For each data point that you find, visit the source url to confirm numbers.

{TASK}
""")


def check_reasoning_and_plot(
    final_answer: object,  # noqa: ARG001 - part of the check signature
    agent_memory: AgentMemory,
    agent: CodeAgent | None = None,  # noqa: ARG001 - smolagents 1.26 passes the agent too
) -> bool:
    """Reject the final answer unless the map was saved and made with px.scatter_map."""
    if not MAP_FILE.exists():
        msg = f"Make sure to save the plot under {MAP_FILE}!"
        raise FileNotFoundError(msg)
    if "scatter_map" not in str(agent_memory.get_succinct_steps()):
        msg = "To pass, the plot should be made using px.scatter_map and not any other method."
        raise ValueError(msg)
    print(f"Feedback: PASS, {MAP_FILE} exists and was made with px.scatter_map.")  # noqa: T201
    return True


def multi_agent() -> object:
    """Run a manager agent that delegates web research to a managed web agent."""
    MAP_FILE.unlink(missing_ok=True)  # The check must see a map from this run
    web_agent = CodeAgent(
        model=local_model(),
        tools=web_tools(),
        name="web_agent",
        description="Browses the web to find information",
        verbosity_level=0,
        max_steps=5,
    )
    manager_agent = CodeAgent(
        model=local_model(),
        tools=[calculate_cargo_travel_time],
        managed_agents=[web_agent],
        # "plotly.*" rather than the course's "plotly": smolagents only allows
        # `import plotly.express` when submodules are authorized. "_plotly_utils.*" is
        # where `px.colors.sequential.Magma` from the plotting example really lives.
        additional_authorized_imports=[
            "geopandas",
            "plotly.*",
            "_plotly_utils.*",
            "shapely",
            "json",
            "pandas",
            "numpy",
        ],
        planning_interval=5,
        verbosity_level=2,
        final_answer_checks=[check_reasoning_and_plot],
        max_steps=8,
    )
    manager_agent.visualize()
    return manager_agent.run(f"""
Find all Batman filming locations in the world, calculate the time to transfer via cargo plane to here (we're in Gotham, 40.7128° N, 74.0060° W).
Also give me some supercar factories with the same cargo plane transfer time. You need at least 6 points in total.
Represent this as spatial map of the world, with the locations represented as scatter points with a color that depends on the travel time, and save it to {MAP_FILE}!

Here's an example of how to plot and return a map:
import plotly.express as px
df = px.data.carshare()
fig = px.scatter_map(df, lat="centroid_lat", lon="centroid_lon", text="name", color="peak_hour", size=100,
     color_continuous_scale=px.colors.sequential.Magma, size_max=15, zoom=1)
fig.write_html("{MAP_FILE}")
final_answer(fig)

Never try to process strings using code: when you have a string to read, just print it and you'll see it.
""")  # noqa: E501


EXAMPLES = {
    "tool": tool_only,
    "baseline": baseline,
    "planning": planning,
    "multi_agent": multi_agent,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

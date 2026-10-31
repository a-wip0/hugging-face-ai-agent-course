"""Unit 2.1 "Inspecting traces with OpenTelemetry and Langfuse", ported to local services.

Traces go to the self-hosted Langfuse in `langfuse-stack/` instead of Langfuse Cloud, and the
traced run is the local `alfred` example instead of the course's `from_hub` agent.

Usage: uv run --env-file .env unit2_1_smolagents/telemetry.py
"""

import sys

from code_agents import alfred
from langfuse import get_client
from openinference.instrumentation.smolagents import SmolagentsInstrumentor

# Reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL from the environment.
langfuse = get_client()

if not langfuse.auth_check():
    sys.exit("Langfuse authentication failed. Check .env and that the langfuse stack is up.")
print("Langfuse client is authenticated and ready!")  # noqa: T201

SmolagentsInstrumentor().instrument()

alfred()

# Spans are exported in batches; send any still buffered before the process exits.
langfuse.flush()

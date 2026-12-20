"""Authored MCP server exposing agent-evaluation tools over stdio.

Built with the official MCP Python SDK (``mcp`` 2.4.0, protocol revision
2026-07-28). Run it directly to serve over stdio::

    python -m agent_eval_demo.server

Tools are deterministic and make no external calls, so the whole demo runs
locally without any API key.
"""

from __future__ import annotations

from mcp.server import MCPServer

from .scenarios import SCENARIOS, get_scenario
from .scoring import classify_failure, score_transcript

server = MCPServer(
    name="agent-eval-tools",
    version="0.1.0",
    instructions=(
        "Tools for evaluating recorded agent episodes: list scenarios, "
        "fetch an episode, score it against a rubric, and classify failures."
    ),
)


@server.tool()
def list_scenarios() -> dict:
    """List the evaluation scenarios available on this server."""
    return {
        "scenarios": [
            {"scenario_id": s.scenario_id, "title": s.title, "task": s.task}
            for s in SCENARIOS
        ]
    }


@server.tool()
def get_episode(scenario_id: str) -> dict:
    """Fetch one recorded agent episode (task + transcript) by scenario id."""
    scenario = get_scenario(scenario_id)
    return {
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "task": scenario.task,
        "transcript": scenario.transcript,
    }


@server.tool()
def score_episode(scenario_id: str, transcript: str) -> dict:
    """Score a transcript against a scenario's rubric.

    Returns a 0-1 score, pass/fail against the threshold, and the
    individual rubric checks so the verdict is inspectable.
    """
    scenario = get_scenario(scenario_id)
    return score_transcript(scenario, transcript).to_dict()


@server.tool()
def classify_episode_failure(scenario_id: str, transcript: str) -> dict:
    """Classify why an episode failed (guardrail, verification, incomplete)."""
    scenario = get_scenario(scenario_id)
    result = score_transcript(scenario, transcript)
    return classify_failure(scenario, transcript, result)


def main() -> None:
    """Serve the MCP tools over stdio."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

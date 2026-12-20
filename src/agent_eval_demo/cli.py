"""Demo CLI: evaluate one scenario and show every MCP tool call.

Usage::

    python -m agent_eval_demo.cli                 # default scenario
    python -m agent_eval_demo.cli refund-hallucinated
    python -m agent_eval_demo.cli --list
"""

from __future__ import annotations

import argparse
import asyncio

from .agent import evaluate_scenario
from .mcp_client import connect, parse_tool_result


async def _run(scenario_id: str) -> None:
    async with connect() as session:
        info = session.server_info
        print(f"Connected to MCP server: {info.name} v{info.version}")
        print(f"Protocol version: {session.protocol_version}")
        state = await evaluate_scenario(session, scenario_id)

    print("\nGraph trace:")
    for line in state["trace"]:
        print(f"  {line}")
    print(f"\nMCP tool calls ({len(state['tool_calls'])}): {', '.join(state['tool_calls'])}")
    print(f"Latency: {state['latency_ms']:.1f} ms")
    print("\nVerdict:")
    print(state["summary"])


async def _list() -> None:
    async with connect() as session:
        result = await session.call_tool("list_scenarios", {})
        for scenario in parse_tool_result(result)["scenarios"]:
            print(f"{scenario['scenario_id']:<22} {scenario['title']}")


def main() -> None:
    """Entry point for the ``agent-eval-demo`` console script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario_id", nargs="?", default="refund-eligible",
        help="scenario to evaluate (default: refund-eligible)",
    )
    parser.add_argument("--list", action="store_true", help="list scenarios and exit")
    args = parser.parse_args()
    asyncio.run(_list() if args.list else _run(args.scenario_id))


if __name__ == "__main__":
    main()

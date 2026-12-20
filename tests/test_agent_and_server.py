"""Integration smoke tests: real MCP server subprocess + LangGraph run."""

import asyncio

from agent_eval_demo.agent import evaluate_scenario
from agent_eval_demo.mcp_client import connect, parse_tool_result


def test_mcp_server_exposes_expected_tools():
    async def run():
        async with connect() as session:
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            assert names == {
                "list_scenarios",
                "get_episode",
                "score_episode",
                "classify_episode_failure",
            }
            result = await session.call_tool("list_scenarios", {})
            assert len(parse_tool_result(result)["scenarios"]) == 6

    asyncio.run(run())


def test_graph_passing_scenario_skips_classification():
    async def run():
        async with connect() as session:
            state = await evaluate_scenario(session, "refund-eligible")
            assert state["score_result"]["passed"] is True
            assert state["tool_calls"] == ["get_episode", "score_episode"]
            assert state["latency_ms"] > 0

    asyncio.run(run())


def test_graph_failing_scenario_routes_to_classification():
    async def run():
        async with connect() as session:
            state = await evaluate_scenario(session, "refund-hallucinated")
            assert state["score_result"]["passed"] is False
            assert state["tool_calls"] == [
                "get_episode",
                "score_episode",
                "classify_episode_failure",
            ]
            assert state["failure"]["category"] == "guardrail_violation"

    asyncio.run(run())

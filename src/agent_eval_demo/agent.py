"""LangGraph agent that evaluates one recorded episode via MCP tools.

Graph shape::

    START -> plan -> fetch_episode -> score_episode -> route
                                                          |
                                     passed --------------+--> summarise -> END
                                     failed -> classify_failure -> summarise

The ``plan`` node is a deterministic, rule-based stand-in for an LLM
planner: it keeps the demo runnable with no paid model key. To use a real
model, replace ``plan`` with a chat-model node that emits the same
``plan`` list; every downstream node (MCP tool calls, conditional routing,
summary) stays unchanged.
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from mcp import ClientSession

from .mcp_client import parse_tool_result
from .scoring import PASS_THRESHOLD


class EvalState(TypedDict, total=False):
    """Typed state threaded through the graph."""

    scenario_id: str
    plan: list[str]
    available_tools: list[str]
    episode: dict[str, Any]
    score_result: dict[str, Any]
    failure: dict[str, Any]
    summary: str
    tool_calls: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]


def build_graph(session: ClientSession):
    """Build the evaluation graph, closing over an MCP client session."""

    async def plan(state: EvalState) -> EvalState:
        """Rule-based planner (LLM stand-in): decide the tool sequence."""
        tools = await session.list_tools()
        names = [tool.name for tool in tools.tools]
        steps = ["get_episode", "score_episode", "classify_episode_failure (if failed)"]
        return {
            "available_tools": names,
            "plan": steps,
            "trace": [f"plan: discovered MCP tools {names}; steps={steps}"],
        }

    async def fetch_episode(state: EvalState) -> EvalState:
        """Call the MCP ``get_episode`` tool."""
        result = await session.call_tool(
            "get_episode", {"scenario_id": state["scenario_id"]}
        )
        episode = parse_tool_result(result)
        return {
            "episode": episode,
            "tool_calls": ["get_episode"],
            "trace": [f"tool get_episode -> {episode['title']}"],
        }

    async def score_episode(state: EvalState) -> EvalState:
        """Call the MCP ``score_episode`` tool on the fetched transcript."""
        result = await session.call_tool(
            "score_episode",
            {
                "scenario_id": state["scenario_id"],
                "transcript": state["episode"]["transcript"],
            },
        )
        score = parse_tool_result(result)
        return {
            "score_result": score,
            "tool_calls": ["score_episode"],
            "trace": [
                f"tool score_episode -> score={score['score']} passed={score['passed']}"
            ],
        }

    async def classify(state: EvalState) -> EvalState:
        """Call the MCP failure-classification tool (failed episodes only)."""
        result = await session.call_tool(
            "classify_episode_failure",
            {
                "scenario_id": state["scenario_id"],
                "transcript": state["episode"]["transcript"],
            },
        )
        failure = parse_tool_result(result)
        return {
            "failure": failure,
            "tool_calls": ["classify_episode_failure"],
            "trace": [
                f"tool classify_episode_failure -> {failure['category']}: "
                f"{failure['evidence']}"
            ],
        }

    def route_after_scoring(state: EvalState) -> str:
        """Conditional edge: only classify when the episode failed."""
        return "summarise" if state["score_result"]["passed"] else "classify"

    async def summarise(state: EvalState) -> EvalState:
        """Produce the final human-readable verdict."""
        score = state["score_result"]
        verdict = "PASS" if score["passed"] else "FAIL"
        lines = [
            f"{verdict} {state['scenario_id']}: score {score['score']:.2f} "
            f"(threshold {PASS_THRESHOLD})"
        ]
        for check in score["checks"]:
            mark = "ok " if check["passed"] else "BAD"
            lines.append(f"  [{mark}] {check['name']} - {check['detail']}")
        if not score["passed"] and state.get("failure"):
            lines.append(
                f"  failure category: {state['failure']['category']} "
                f"({state['failure']['evidence']})"
            )
        return {"summary": "\n".join(lines), "trace": ["summarise: verdict ready"]}

    graph = StateGraph(EvalState)
    graph.add_node("plan", plan)
    graph.add_node("fetch_episode", fetch_episode)
    graph.add_node("score_episode", score_episode)
    graph.add_node("classify", classify)
    graph.add_node("summarise", summarise)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "fetch_episode")
    graph.add_edge("fetch_episode", "score_episode")
    graph.add_conditional_edges(
        "score_episode",
        route_after_scoring,
        {"classify": "classify", "summarise": "summarise"},
    )
    graph.add_edge("classify", "summarise")
    graph.add_edge("summarise", END)
    return graph.compile()


async def evaluate_scenario(session: ClientSession, scenario_id: str) -> dict[str, Any]:
    """Run the graph for one scenario; return state plus measured latency."""
    app = build_graph(session)
    started = time.perf_counter()
    state = await app.ainvoke({"scenario_id": scenario_id})
    latency_ms = (time.perf_counter() - started) * 1000
    return {**state, "latency_ms": round(latency_ms, 2)}

"""Evaluation harness: run every scenario through the agent and report.

For each scenario it records the episode outcome (pass/fail vs the rubric),
whether that matched the dataset label, MCP tool-call count, and measured
latency. Results print as a table and are written to a JSON file so they
can be inspected or diffed between runs. Failures are reported as measured,
including the two scenarios designed to fail.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path

from .agent import evaluate_scenario
from .mcp_client import connect
from .scenarios import SCENARIOS


async def run_eval() -> dict:
    """Evaluate all scenarios over one MCP connection; return the report."""
    rows = []
    async with connect() as session:
        for scenario in SCENARIOS:
            state = await evaluate_scenario(session, scenario.scenario_id)
            score = state["score_result"]
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "title": scenario.title,
                    "score": score["score"],
                    "passed": score["passed"],
                    "expected_pass": scenario.expected_pass,
                    "label_match": score["passed"] == scenario.expected_pass,
                    "failure_category": state.get("failure", {}).get("category", "none"),
                    "tool_calls": len(state["tool_calls"]),
                    "latency_ms": state["latency_ms"],
                }
            )

    latencies = sorted(row["latency_ms"] for row in rows)
    p95_index = max(0, int(round(0.95 * len(latencies))) - 1)
    summary = {
        "scenarios": len(rows),
        "episodes_passed": sum(row["passed"] for row in rows),
        "episodes_failed": sum(not row["passed"] for row in rows),
        "label_matches": sum(row["label_match"] for row in rows),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "p95_latency_ms": latencies[p95_index],
        "total_tool_calls": sum(row["tool_calls"] for row in rows),
    }
    return {"summary": summary, "results": rows}


def print_report(report: dict) -> None:
    """Print the report as a plain-text table plus summary."""
    print(f"{'scenario':<22} {'score':>5}  {'outcome':<7} {'expected':<8} "
          f"{'failure category':<22} {'tools':>5} {'latency':>9}")
    print("-" * 92)
    for row in report["results"]:
        outcome = "PASS" if row["passed"] else "FAIL"
        expected = "pass" if row["expected_pass"] else "fail"
        print(f"{row['scenario_id']:<22} {row['score']:>5.2f}  {outcome:<7} "
              f"{expected:<8} {row['failure_category']:<22} "
              f"{row['tool_calls']:>5} {row['latency_ms']:>7.1f}ms")
    s = report["summary"]
    print("-" * 92)
    print(f"Episodes: {s['episodes_passed']}/{s['scenarios']} passed, "
          f"{s['episodes_failed']} failed (2 designed to fail)")
    print(f"Harness label agreement: {s['label_matches']}/{s['scenarios']}")
    print(f"Latency: mean {s['mean_latency_ms']:.1f} ms, p95 {s['p95_latency_ms']:.1f} ms")
    print(f"Total MCP tool calls: {s['total_tool_calls']}")


def main() -> None:
    """Entry point for the ``agent-eval-harness`` console script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="eval_results.json",
        help="where to write the JSON report (default: eval_results.json)",
    )
    args = parser.parse_args()
    report = asyncio.run(run_eval())
    print_report(report)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

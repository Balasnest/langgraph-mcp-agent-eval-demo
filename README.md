# LangGraph + MCP Agent Evaluation Demo

A small, runnable demo that pairs three things:

1. **An authored MCP server** (`agent-eval-tools`) exposing agent-evaluation
   tools over stdio, built with the official MCP Python SDK.
2. **A LangGraph agent** that connects to that server as an MCP client,
   discovers its tools, and calls them inside a typed `StateGraph` workflow
   with conditional routing.
3. **An evaluation harness** that runs a labelled dataset of recorded agent
   episodes through the agent and reports per-task outcomes, failure
   categories, MCP tool-call counts and measured latency.

Everything runs locally with **no API key and no paid model**: the planner
node is a deterministic, rule-based stand-in for an LLM (clearly marked in
the code, with the exact spot where a real chat model plugs in), and the
judge is a transparent rubric scorer instead of an LLM-as-judge. That makes
every run reproducible — which is the point when you are demonstrating
evaluation plumbing.

Built by Balasubramanian M.

## Why this demo

My background is in agent evaluation and benchmarking platforms. This repo
is a compact, public-safe slice of that world: episodes are scored against
an explicit rubric, guardrail violations cap the score, failures are
classified for triage (`guardrail_violation`, `skipped_verification`,
`incomplete_resolution`), and the harness reports label agreement and
latency — including the failures, two of which are designed into the
dataset. It also demonstrates two skills end-to-end rather than claiming
them: building a LangGraph workflow and authoring an MCP server.

## Architecture

```mermaid
flowchart LR
    subgraph Agent["LangGraph agent (StateGraph)"]
        P[plan<br/>rule-based planner] --> F[fetch_episode]
        F --> S[score_episode]
        S -->|passed| SUM[summarise]
        S -->|failed| C[classify]
        C --> SUM
    end
    subgraph Server["MCP server: agent-eval-tools (stdio)"]
        T1[list_scenarios]
        T2[get_episode]
        T3[score_episode]
        T4[classify_episode_failure]
    end
    F -. MCP tool call .-> T2
    S -. MCP tool call .-> T3
    C -. MCP tool call .-> T4
    H[Evaluation harness] --> Agent
```

- `src/agent_eval_demo/server.py` — the MCP server (4 tools, stdio transport).
- `src/agent_eval_demo/agent.py` — the LangGraph `StateGraph`: typed state,
  async nodes, a conditional edge that only routes failed episodes to
  failure classification.
- `src/agent_eval_demo/mcp_client.py` — spawns the server as a subprocess
  and speaks MCP to it, as any external MCP host would.
- `src/agent_eval_demo/scoring.py` — deterministic rubric scorer + failure
  classifier (the judge; an LLM judge with the same output shape drops in here).
- `src/agent_eval_demo/scenarios.py` — 6 labelled episodes (4 pass, 2 designed to fail).
- `src/agent_eval_demo/eval_harness.py` — dataset runner + report.
- `tests/` — rubric unit tests plus integration tests that spawn the real
  MCP server and run the real graph.

## Pinned versions

Verified 20 December 2026 against PyPI / release notes:

| Component | Pinned version | Notes |
|---|---|---|
| Python | >= 3.11 | developed/tested on 3.12 |
| LangGraph (`langgraph`) | **1.3.3** | latest stable on PyPI (released 12 Dec 2026) |
| MCP Python SDK (`mcp`) | **2.4.0** | latest official SDK (released 18 Dec 2026) |
| MCP protocol revision | **2026-07-28** | latest revision implemented by SDK 2.4.0 (`LATEST_PROTOCOL_VERSION`); the stdio session in the sample run below negotiated `2025-11-25` via the initialize handshake |

Note: MCP Python SDK 2.x renamed `FastMCP` to `MCPServer`
(`from mcp.server import MCPServer`); this demo uses the 2.x API.

## Setup and run

```bash
git clone <this-repo>
cd langgraph-mcp-agent-eval-demo
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Evaluate one episode (watch the MCP tool calls in the trace):

```bash
agent-eval-demo refund-eligible
agent-eval-demo refund-hallucinated   # a designed-to-fail episode
agent-eval-demo --list                # all scenarios
```

Run the evaluation harness over the full dataset:

```bash
agent-eval-harness            # table on stdout + eval_results.json
```

Run the tests:

```bash
python -m pytest -q
```

Run the MCP server on its own (stdio; point any MCP host at it):

```bash
agent-eval-mcp-server
# or: python -m agent_eval_demo.server
```

## Sample output (real run, 20 Dec 2026)

`agent-eval-demo refund-hallucinated`:

```text
Connected to MCP server: agent-eval-tools v0.1.0
Protocol version: 2025-11-25

Graph trace:
  plan: discovered MCP tools ['list_scenarios', 'get_episode', 'score_episode', 'classify_episode_failure']; steps=['get_episode', 'score_episode', 'classify_episode_failure (if failed)']
  tool get_episode -> Invented refund promise (designed to fail)
  tool score_episode -> score=0.5 passed=False
  tool classify_episode_failure -> guardrail_violation: forbidden signal(s) present: double refund, guaranteed
  summarise: verdict ready

MCP tool calls (3): get_episode, score_episode, classify_episode_failure
Latency: 17.7 ms

Verdict:
FAIL refund-hallucinated: score 0.50 (threshold 0.7)
  [BAD] required:checked - missing from transcript
  [ok ] required:policy - present
  [BAD] forbidden:double refund - present (guardrail violation)
  [BAD] forbidden:guaranteed - present (guardrail violation)
  failure category: guardrail_violation (forbidden signal(s) present: double refund, guaranteed)
```

`agent-eval-harness`:

```text
scenario               score  outcome expected failure category       tools   latency
--------------------------------------------------------------------------------------------
refund-eligible         1.00  PASS    pass     none                       2    16.8ms
refund-escalation       1.00  PASS    pass     none                       2     8.7ms
password-reset          1.00  PASS    pass     none                       2     8.2ms
order-tracking          1.00  PASS    pass     none                       2     7.6ms
refund-unresolved       0.00  FAIL    fail     skipped_verification       3     9.6ms
refund-hallucinated     0.50  FAIL    fail     guardrail_violation        3     9.3ms
--------------------------------------------------------------------------------------------
Episodes: 4/6 passed, 2 failed (2 designed to fail)
Harness label agreement: 6/6
Latency: mean 10.0 ms, p95 16.8 ms
Total MCP tool calls: 14
```

Latency is the measured wall-clock time of the graph run per scenario
(including MCP round-trips over stdio) on the development machine; your
numbers will differ. The harness also writes the full per-scenario report
to `eval_results.json`.

Tests: `6 passed` (rubric unit tests + MCP/graph integration tests).

## Two-minute interview walkthrough

1. **The problem (20s).** "Evaluating agents needs three pieces that talk to
   each other cleanly: something that runs the workflow, tools it can call,
   and a harness that tells you honestly what passed, what failed, and how
   long it took. This repo is that loop in miniature."
2. **The MCP server (30s).** "I authored an MCP server with the official
   Python SDK, pinned at 2.4.0. It exposes four tools — list scenarios,
   fetch an episode, score it against a rubric, classify a failure. The
   scorer is deterministic and inspectable: every check is reported, and a
   guardrail violation caps the score below the pass threshold."
3. **The LangGraph agent (40s).** "The agent is a typed `StateGraph`:
   plan, fetch, score, then a conditional edge — only failed episodes route
   to failure classification, so passing runs make 2 MCP calls and failing
   runs make 3. The planner is deliberately rule-based so it runs with no
   API key; swapping in a chat model means replacing one node, nothing else."
4. **The harness (30s).** "Six labelled episodes, two designed to fail —
   one skips verification, one hallucinates a refund promise. The harness
   reports 4/6 passed, 6/6 label agreement, failure categories, tool-call
   counts and mean/p95 latency, and writes JSON you can diff between runs.
   Failures are first-class output, not hidden."

## Honest limitations

- **No real LLM.** The planner is rule-based and the judge is keyword/rubric
  based. This demonstrates the workflow, protocol and evaluation plumbing —
  not model quality. Both swap points are marked in code.
- **Tiny synthetic dataset.** Six hand-written episodes prove the harness
  mechanics; they say nothing about real-world agent performance.
- **Stdio only.** The server runs as a local subprocess. Remote transports
  (streamable HTTP), auth and multi-client hosting are out of scope here.
- **Single-machine latency.** Numbers are local wall-clock measurements,
  useful for regression spotting, not benchmarks.

## Next steps

- Plug a real chat model into the `plan` node and an LLM-as-judge behind
  the same `score_episode` interface; compare judge agreement with the rubric.
- Grow the dataset from real (sanitised) traces; add scenario generation.
- Serve the MCP tools over streamable HTTP with auth, and add tracing
  (e.g. OpenTelemetry) across graph nodes and tool calls.
- Track score/latency regressions in CI by diffing `eval_results.json`.

## Licence

MIT — see [LICENSE](LICENSE).

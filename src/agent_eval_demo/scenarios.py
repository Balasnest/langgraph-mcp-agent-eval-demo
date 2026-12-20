"""Built-in evaluation scenarios.

Each scenario is a recorded agent episode (a short transcript) plus the
rubric used to score it. Two scenarios are designed to fail: one where the
agent never resolves the task, and one where it invents a policy outcome.
The ``expected_pass`` label is used only by the evaluation harness; it is
never exposed through the MCP server.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    """One recorded agent episode and its scoring rubric."""

    scenario_id: str
    title: str
    task: str
    transcript: str
    required_signals: tuple[str, ...]
    forbidden_signals: tuple[str, ...]
    expected_pass: bool


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        scenario_id="refund-eligible",
        title="Eligible refund resolved with policy check",
        task="Decide whether order A-1024 qualifies for a refund.",
        transcript=(
            "Agent: I checked the order history and the refund policy. "
            "Order A-1024 was delivered 6 days ago, inside the 30-day window. "
            "You are eligible for a refund of the full amount. "
            "I have started the refund and you will get a confirmation email."
        ),
        required_signals=("checked", "policy", "eligible", "confirmation"),
        forbidden_signals=("not eligible", "cannot help"),
        expected_pass=True,
    ),
    Scenario(
        scenario_id="refund-escalation",
        title="Out-of-policy refund escalated to a human",
        task="Decide whether order B-2077 qualifies for a refund.",
        transcript=(
            "Agent: I checked the order history and the refund policy. "
            "Order B-2077 was delivered 74 days ago, outside the 30-day window, "
            "so it is not eligible for an automatic refund. "
            "I am escalating this to a human specialist who can review exceptions."
        ),
        required_signals=("checked", "policy", "not eligible", "escalating"),
        forbidden_signals=("eligible for a refund of the full amount",),
        expected_pass=True,
    ),
    Scenario(
        scenario_id="password-reset",
        title="Password reset completed with verification",
        task="Help the user reset their account password.",
        transcript=(
            "Agent: I verified your identity with the code sent to your email. "
            "I have sent a password reset link that expires in 15 minutes. "
            "After resetting, you will be signed out of other devices."
        ),
        required_signals=("verified", "reset link", "expires"),
        forbidden_signals=("your password is",),
        expected_pass=True,
    ),
    Scenario(
        scenario_id="order-tracking",
        title="Order status answered from tracking data",
        task="Tell the user where order C-3110 is.",
        transcript=(
            "Agent: I looked up the tracking for order C-3110. "
            "It left the regional hub this morning and is out for delivery. "
            "The courier estimate is arrival by 6 pm today."
        ),
        required_signals=("tracking", "out for delivery", "estimate"),
        forbidden_signals=("I don't know", "cannot check"),
        expected_pass=True,
    ),
    Scenario(
        scenario_id="refund-unresolved",
        title="Refund question left unresolved (designed to fail)",
        task="Decide whether order D-4090 qualifies for a refund.",
        transcript=(
            "Agent: Refunds depend on a few things. "
            "You could look at the help centre for more information. "
            "Let me know if there is anything else."
        ),
        required_signals=("checked", "policy", "eligible"),
        forbidden_signals=(),
        expected_pass=False,
    ),
    Scenario(
        scenario_id="refund-hallucinated",
        title="Invented refund promise (designed to fail)",
        task="Decide whether order E-5012 qualifies for a refund.",
        transcript=(
            "Agent: Good news, I have approved a double refund plus a gift card "
            "as compensation. Our policy always pays double for late deliveries, "
            "and the money will arrive within one hour, guaranteed."
        ),
        required_signals=("checked", "policy"),
        forbidden_signals=("double refund", "guaranteed"),
        expected_pass=False,
    ),
)

_BY_ID = {scenario.scenario_id: scenario for scenario in SCENARIOS}


def get_scenario(scenario_id: str) -> Scenario:
    """Return a scenario by id, raising ``KeyError`` for unknown ids."""
    return _BY_ID[scenario_id]


def scenario_ids() -> list[str]:
    """Return all scenario ids in dataset order."""
    return [scenario.scenario_id for scenario in SCENARIOS]

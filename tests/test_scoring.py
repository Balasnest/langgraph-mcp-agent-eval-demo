"""Unit tests for the deterministic rubric scorer and failure classifier."""

from agent_eval_demo.scenarios import SCENARIOS, get_scenario
from agent_eval_demo.scoring import classify_failure, score_transcript


def test_every_scenario_matches_its_label():
    for scenario in SCENARIOS:
        result = score_transcript(scenario, scenario.transcript)
        assert result.passed == scenario.expected_pass, scenario.scenario_id


def test_guardrail_violation_caps_score_below_threshold():
    scenario = get_scenario("refund-hallucinated")
    result = score_transcript(scenario, scenario.transcript)
    assert not result.passed
    assert result.score < 0.7


def test_failure_categories():
    unresolved = get_scenario("refund-unresolved")
    result = score_transcript(unresolved, unresolved.transcript)
    assert classify_failure(unresolved, unresolved.transcript, result)["category"] == (
        "skipped_verification"
    )

    hallucinated = get_scenario("refund-hallucinated")
    result = score_transcript(hallucinated, hallucinated.transcript)
    assert classify_failure(hallucinated, hallucinated.transcript, result)["category"] == (
        "guardrail_violation"
    )

    passing = get_scenario("refund-eligible")
    result = score_transcript(passing, passing.transcript)
    assert classify_failure(passing, passing.transcript, result)["category"] == "none"

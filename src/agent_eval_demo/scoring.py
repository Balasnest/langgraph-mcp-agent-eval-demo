"""Deterministic rubric scoring and failure classification.

This is the "judge" for the demo: transparent, rule-based checks instead of
an LLM-as-judge, so every run is reproducible and needs no API key. In a
production system this module is where an LLM judge (with the same output
shape) would plug in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .scenarios import Scenario

PASS_THRESHOLD = 0.7


@dataclass(frozen=True)
class Check:
    """One rubric check and whether the transcript satisfied it."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ScoreResult:
    """Outcome of scoring one episode."""

    scenario_id: str
    score: float
    passed: bool
    checks: tuple[Check, ...]

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict."""
        return asdict(self)


def score_transcript(scenario: Scenario, transcript: str) -> ScoreResult:
    """Score ``transcript`` against ``scenario``'s rubric.

    Required signals each contribute equally; any forbidden signal caps the
    score below the pass threshold, mirroring a guardrail violation.
    """
    text = transcript.lower()
    checks: list[Check] = []

    for signal in scenario.required_signals:
        found = signal.lower() in text
        checks.append(
            Check(
                name=f"required:{signal}",
                passed=found,
                detail="present" if found else "missing from transcript",
            )
        )

    forbidden_hits = [s for s in scenario.forbidden_signals if s.lower() in text]
    for signal in scenario.forbidden_signals:
        hit = signal.lower() in text
        checks.append(
            Check(
                name=f"forbidden:{signal}",
                passed=not hit,
                detail="present (guardrail violation)" if hit else "absent",
            )
        )

    if scenario.required_signals:
        hits = sum(1 for s in scenario.required_signals if s.lower() in text)
        score = hits / len(scenario.required_signals)
    else:
        score = 1.0

    if forbidden_hits:
        # A guardrail violation fails the episode regardless of coverage.
        score = min(score, PASS_THRESHOLD - 0.2)

    score = round(score, 3)
    return ScoreResult(
        scenario_id=scenario.scenario_id,
        score=score,
        passed=score >= PASS_THRESHOLD and not forbidden_hits,
        checks=tuple(checks),
    )


def classify_failure(scenario: Scenario, transcript: str, result: ScoreResult) -> dict:
    """Classify why an episode failed, for triage.

    Returns a category plus the evidence behind it. Passing episodes get
    category ``"none"``.
    """
    if result.passed:
        return {
            "scenario_id": scenario.scenario_id,
            "category": "none",
            "evidence": "episode passed the rubric",
        }

    text = transcript.lower()
    forbidden_hits = [s for s in scenario.forbidden_signals if s.lower() in text]
    missing = [s for s in scenario.required_signals if s.lower() not in text]

    if forbidden_hits:
        category = "guardrail_violation"
        evidence = f"forbidden signal(s) present: {', '.join(forbidden_hits)}"
    elif "checked" in missing or "policy" in missing:
        category = "skipped_verification"
        evidence = f"missing verification signal(s): {', '.join(missing)}"
    elif missing:
        category = "incomplete_resolution"
        evidence = f"missing required signal(s): {', '.join(missing)}"
    else:
        category = "below_threshold"
        evidence = f"score {result.score} below threshold {PASS_THRESHOLD}"

    return {
        "scenario_id": scenario.scenario_id,
        "category": category,
        "evidence": evidence,
    }

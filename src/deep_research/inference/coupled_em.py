"""Pure E-step calculations; no LLM, graph mutations or synthetic observations."""

from __future__ import annotations

from collections import defaultdict
import math
from ..belief.state import UserBelief, Particle
from ..utils.numbers import probability
from .types import Question, Assessment
from .base import BaseInference


def assess(
    belief: UserBelief,
    votes: dict[str, dict[str, str]],
    questions: list[Question],
    research_value: float = 0.05,
    *,
    samples: list[Particle] | None = None,
    _decision_rule=None,
) -> Assessment:
    """Weighted sample expectation; questions reduce the SAME E-step dispersion.

    Votes are aligned action categories per claim and particle, not arbitrary tree IDs.
    Research value is an explicit heuristic opportunity cost, not calibrated VOI.
    """
    belief.validate()
    probability(research_value)
    samples = belief.expectation_samples() if samples is None else samples
    ids = {p.id for p in samples}
    if (
        not ids
        or len(ids) != len(samples)
        or not math.isclose(sum(probability(p.weight) for p in samples), 1, abs_tol=1e-6)
    ):
        raise ValueError("E-step samples require unique IDs and normalized posterior mass")
    categories = {"assign", "propose", "background", "pending"}
    for row in votes.values():
        if set(row) != ids or not set(row.values()) <= categories:
            raise ValueError("each claim needs one valid action for every particle")

    def dispersion(weights):
        result = {}
        for claim, row in votes.items():
            mass = defaultdict(float)
            for pid, weight in weights.items():
                mass[row[pid]] += weight
            result[claim] = dict(mass)
        d = sum(1 - max(row.values()) for row in result.values()) / max(1, len(result))
        return d, result

    weights = {p.id: p.weight for p in samples}
    prior, responsibilities = dispersion(weights)
    axes = {a.id: a for a in belief.axes}
    best, best_value = None, float("-inf")
    question_scores = []
    for q in questions:
        probability(q.cost)
        if (
            q.axis_id not in axes
            or set(q.answers) != ids
            or not q.text.strip()
            or any(not isinstance(v, str) or not v.strip() for v in q.answers.values())
        ):
            raise ValueError("invalid question or answer partition")
        posterior = 0.0
        for label in set(q.answers.values()):
            group = {pid: w for pid, w in weights.items() if q.answers[pid] == label}
            mass = sum(group.values())
            if mass:
                posterior += mass * dispersion({pid: w / mass for pid, w in group.items()})[0]
        gain = max(0, prior - posterior)
        value = axes[q.axis_id].rho * gain - q.cost
        question_scores.append(
            {
                "axis_id": q.axis_id,
                "text": q.text,
                "rho": axes[q.axis_id].rho,
                "expected_posterior_disagreement": posterior,
                "disagreement_gain": gain,
                "cost": q.cost,
                "ask_value": value,
            }
        )
        if value > best_value:
            best, best_value = q, value
    if best is None:
        best_value = 0.0
    result = Assessment(
        prior,
        best,
        best_value,
        research_value,
        "research",
        responsibilities,
        samples,
        votes,
        question_scores,
    )
    result.action = (_decision_rule or choose_action)(result)
    return result


def choose_action(assessment):
    return (
        "ask"
        if assessment.question is not None
        and assessment.ask_value > max(0, assessment.research_value)
        else "research"
    )


class CoupledEMInference(BaseInference):
    """Current heuristic VOI over the same local action posterior used for projection."""

    def assess(self, belief, votes, questions, research_value=0.05, *, samples=None):
        return assess(
            belief, votes, questions, research_value, samples=samples, _decision_rule=self.decide
        )

    def decide(self, assessment):
        return choose_action(assessment)

"""Inputs and results for one complete user-distribution re-estimation."""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EstimationRequest:
    query: str
    context: str
    corpus: dict
    research: list[dict] = field(default_factory=list)
    projection: dict = field(default_factory=dict)
    shown_claim_ids: list[str] = field(default_factory=list)
    stage: str = "research"
    answer: dict | None = None


@dataclass(frozen=True)
class BeliefEstimate:
    parameters: dict
    explanation: str


def axis_changes(before, after):
    """Audit identity, ordering and meaning separately from parameter changes."""
    old = {a.id: a for a in before.axes}
    new = {a.id: a for a in after.axes}
    return {
        "added": [key for key in new if key not in old],
        "removed": [key for key in old if key not in new],
        "redefined": [
            key
            for key in new
            if key in old
            and any(
                getattr(old[key], field) != getattr(new[key], field)
                for field in ("description", "low", "high")
            )
        ],
        "order_before": list(old),
        "order_after": list(new),
    }

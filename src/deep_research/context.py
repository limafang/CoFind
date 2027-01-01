"""One run's mutable state; component implementations do not own copies of it."""

from __future__ import annotations
from dataclasses import dataclass, field
from .graph import WorldGraph
from .models import Plan
from .researcher.base import ResearchRequest


@dataclass
class RunContext:
    query: str
    graph: WorldGraph
    plan: Plan = field(default_factory=Plan)
    feedback: dict = field(
        default_factory=lambda: {"covered": [], "duplicates": [], "gaps": [], "conflicts": []}
    )
    diagnostic: dict = field(
        default_factory=lambda: {
            "plan_status": "researching",
            "goal_count": 0,
            "goals": [],
            "total_claims": 0,
            "total_evidence": 0,
            "total_sources": 0,
            "new_claims_this_round": 0,
            "new_evidence_this_round": 0,
            "unresolved_count": 0,
            "pending_count": 0,
        }
    )
    stable_count: int = 0
    # Per-round joint-convergence signals in round order, plus the user-side snapshot the next
    # round compares against. Both are observations; neither is a second belief copy.
    signals: list = field(default_factory=list)
    user_snapshot: dict | None = None
    narrative: tuple | None = None
    convergence_snapshot: dict | None = None
    convergence_audits: list[dict] = field(default_factory=list)
    # Rounds the joint rule could not judge, because the user step produced no observation.
    unobserved: list = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    user_context: str = ""
    user: object = None  # The same UserState owned by UserRole, not a second belief copy.

    @property
    def corpus(self):
        return self.graph.corpus

    @property
    def projection(self):
        return self.graph.projection

    def research_request(self, max_rounds, user_context=""):
        return ResearchRequest(
            self.query,
            self.plan.to_dict() if self.plan.goals else None,
            self.graph.summary(),
            self.feedback,
            self.graph.rounds,
            max_rounds,
            self.diagnostic,
            user_context,
        )

"""Shared contract for hypothetical projection judgments and actual view builds."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from .projection import Projection


@dataclass
class ProjectionJudgment:
    votes: dict
    questions: list


@dataclass
class StructureInduction:
    """One structural judgment per posterior sample.

    claims:    {sample_id: {claim_id: concept_id | 'background'}}
    roles:     {sample_id: {concept_id: primary | supporting | not_needed}}
    labels:    {sample_id: {concept_id: short label}}   (optional; may be empty)
    questions: candidate clarifying questions, partitioning sample ids by predicted answer
    """

    claims: dict
    roles: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    questions: list = field(default_factory=list)
    purposes: dict = field(default_factory=dict)
    next_actions: dict = field(default_factory=dict)
    research_state_draws: dict = field(default_factory=dict)


@dataclass
class ProjectionResult:
    projection: Projection
    status: str = "ok"
    issues: list[str] = field(default_factory=list)


class BaseProjector(ABC):
    @abstractmethod
    def judge(self, belief, claims, samples, projection=None) -> ProjectionJudgment: ...

    def induce(self, belief, claims, samples, projection=None, query="") -> StructureInduction:
        """Induce one argument structure per posterior sample.

        Default: not available. Callers fall back to `judge`, so a projector that only
        implements the legacy contract keeps working.
        """
        raise NotImplementedError("this projector cannot induce structures")

    @abstractmethod
    def project(self, graph, user_context="") -> ProjectionResult:
        """Return a candidate without mutating the input graph or corpus."""

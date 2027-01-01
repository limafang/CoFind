"""Replaceable research round contract; implementations own parsing and repair."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from ..models import PlannerResponse
from ..prompts.researcher import render_round_prompt


@dataclass(frozen=True)
class ResearchRequest:
    query: str
    plan: dict | None
    graph_summary: dict
    feedback: dict
    round_no: int
    max_rounds: int
    diagnostic: dict
    user_context: str = ""

    def render(self) -> str:
        prompt = render_round_prompt(
            self.query,
            self.plan,
            self.graph_summary,
            self.feedback,
            self.round_no,
            self.max_rounds,
            self.diagnostic,
        )
        return prompt + "\n" + self.user_context if self.user_context else prompt


@dataclass
class ResearchBatch:
    response: PlannerResponse | None
    prompt: str
    raw_response: str = ""
    error: str = ""
    errors: list[str] = field(default_factory=list)


class BaseResearcher(ABC):
    @abstractmethod
    def research(self, request: ResearchRequest) -> ResearchBatch:
        """Return a validated batch or an explicit failed batch; never edit C/G/b."""

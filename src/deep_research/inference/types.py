from __future__ import annotations
from dataclasses import asdict, dataclass, field
from ..belief.state import Particle


@dataclass
class Question:
    axis_id: str
    text: str
    # Possible clear answers partition particles, not real user observations.
    answers: dict[str, str]
    cost: float = 0.02
    # axis_id remains the first axis for older readers; bundles record every axis.
    axis_ids: list[str] = field(default_factory=list)


@dataclass
class Assessment:
    disagreement: float
    question: Question | None
    ask_value: float
    research_value: float
    action: str
    responsibilities: dict[str, dict[str, float]]
    samples: list[Particle] = field(default_factory=list)
    votes: dict[str, dict[str, str]] = field(default_factory=dict)
    question_scores: list[dict] = field(default_factory=list)
    research_state: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

"""Report writers return content; the workflow recorder owns report.md."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from ..models import Plan
from ..graph import WorldGraph


@dataclass(frozen=True)
class ReportRequest:
    query: str
    plan: Plan
    graph: WorldGraph
    termination: str
    directory: Path
    user_context: str = ""
    user_evidence: dict = field(default_factory=dict)
    conditional_assumptions: list = field(default_factory=list)
    research_limits: dict = field(default_factory=dict)
    answer_notes: list = field(default_factory=list)
    acquisition_elapsed_seconds: float = 0.0
    requested_outputs: list[str] = field(default_factory=list)


@dataclass
class ReportResult:
    markdown: str
    status: str = "ok"
    issues: list[str] = field(default_factory=list)


class BaseWriter(ABC):
    @abstractmethod
    def write(self, request: ReportRequest) -> ReportResult: ...

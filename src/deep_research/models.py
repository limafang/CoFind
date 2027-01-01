from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

GoalStatus = Literal["todo", "doing", "done"]


@dataclass
class PlanGoal:
    id: str
    text: str
    status: GoalStatus = "todo"
    assessment: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any], index: int = 0) -> "PlanGoal":
        text = str(value.get("text", value.get("goal", ""))).strip()
        if not text:
            raise ValueError(f"plan goal {index} has no text")
        goal_id = str(value.get("id") or f"goal-{index + 1}").strip()
        status = str(value.get("status", "todo")).lower()
        if status not in {"todo", "doing", "done"}:
            status = "todo"
        assessment = "" if value.get("assessment") is None else value.get("assessment")
        if not isinstance(assessment, str):
            raise ValueError(f"plan goal {index} assessment must be text")
        return cls(id=goal_id, text=text, status=status, assessment=assessment.strip())  # type: ignore[arg-type]


@dataclass
class Plan:
    goals: list[PlanGoal] = field(default_factory=list)
    current_focus: str = ""
    status: Literal["researching", "done"] = "researching"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Plan":
        goals_raw = value.get("goals", [])
        if not isinstance(goals_raw, list):
            raise ValueError("plan.goals must be a list")
        goals = [
            PlanGoal.from_dict(item, i)
            for i, item in enumerate(goals_raw)
            if isinstance(item, dict)
        ]
        status = str(value.get("status", "researching")).lower()
        if status not in {"researching", "done"}:
            status = "researching"
        return cls(goals=goals, current_focus=str(value.get("current_focus", "")), status=status)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        # Legacy plans retain their serialization/fingerprints until assessed.
        for goal in value["goals"]:
            if not goal["assessment"]:
                goal.pop("assessment")
        return value


@dataclass
class EvidenceInput:
    content: str
    source_url: str = ""
    source_title: str = ""
    publisher: str = ""
    locator: str = ""
    relation: str = "supports"

    @classmethod
    def from_dict(cls, value: dict[str, Any], index: int = 0) -> "EvidenceInput":
        content = str(value.get("content", value.get("claim", ""))).strip()
        if not content:
            raise ValueError(f"evidence {index} has no content")
        relation = str(value.get("relation", "supports")).lower()
        if relation not in {"supports", "contradicts", "qualifies"}:
            relation = "supports"
        return cls(
            content=content,
            source_url=str(value.get("source_url", value.get("url", ""))).strip(),
            source_title=str(value.get("source_title", value.get("title", ""))).strip(),
            publisher=str(value.get("publisher", "")).strip(),
            locator=str(value.get("locator", "")).strip(),
            relation=relation,
        )


@dataclass
class ClaimBlockInput:
    claim: str
    evidence: list[EvidenceInput] = field(default_factory=list)
    synthesis: str = ""
    goal_id: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any], index: int = 0) -> "ClaimBlockInput":
        claim = str(value.get("claim", value.get("statement", ""))).strip()
        if not claim:
            raise ValueError(f"claim block {index} has no claim")
        raw_evidence = value.get("evidence", [])
        if not isinstance(raw_evidence, list):
            raise ValueError(f"claim block {index}.evidence must be a list")
        return cls(
            claim=claim,
            evidence=[
                EvidenceInput.from_dict(item, i)
                for i, item in enumerate(raw_evidence)
                if isinstance(item, dict)
            ],
            synthesis=str(value.get("synthesis", "")).strip(),
            goal_id=str(value.get("goal_id", "")).strip(),
        )


@dataclass
class PlannerResponse:
    plan: Plan
    claim_blocks: list[ClaimBlockInput] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PlannerResponse":
        if not isinstance(value.get("plan"), dict):
            raise ValueError("response.plan must be an object")
        claim_blocks_raw = value.get("claim_blocks")
        if claim_blocks_raw is None:
            claim_blocks_raw = cls._legacy_claim_blocks(value)
        if not isinstance(claim_blocks_raw, list):
            raise ValueError("response.claim_blocks must be a list")
        unresolved_raw = value.get("unresolved", [])
        if not isinstance(unresolved_raw, list):
            unresolved_raw = []
        return cls(
            plan=Plan.from_dict(value["plan"]),
            claim_blocks=[
                ClaimBlockInput.from_dict(item, i)
                for i, item in enumerate(claim_blocks_raw)
                if isinstance(item, dict)
            ],
            unresolved=[str(item).strip() for item in unresolved_raw if str(item).strip()],
        )

    @staticmethod
    def _legacy_claim_blocks(value: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert the old flat evidence response at the boundary only."""
        sources = {
            str(item.get("url", "")): item
            for item in value.get("sources", [])
            if isinstance(item, dict)
        }
        blocks: list[dict[str, Any]] = []
        for item in value.get("evidence", []):
            if not isinstance(item, dict):
                continue
            urls = item.get("sources", [])
            if isinstance(urls, str):
                urls = [urls]
            evidence = []
            for url in urls if isinstance(urls, list) else []:
                source = sources.get(str(url), {})
                evidence.append(
                    {
                        "content": item.get("content", item.get("claim", "")),
                        "source_url": url,
                        "source_title": source.get("title", ""),
                        "publisher": source.get("publisher", ""),
                        "relation": item.get("relation", "supports"),
                    }
                )
            if not evidence:
                evidence.append(
                    {
                        "content": item.get("content", item.get("claim", "")),
                        "relation": item.get("relation", "supports"),
                    }
                )
            blocks.append(
                {"claim": item.get("content", item.get("claim", "")), "evidence": evidence}
            )
        return blocks

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "claim_blocks": [asdict(item) for item in self.claim_blocks],
            "unresolved": self.unresolved,
        }

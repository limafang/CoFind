from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Concept:
    id: str
    title: str
    parent_id: str | None = None
    takeaway: str = ""


@dataclass
class ConceptClaimLink:
    concept_id: str
    claim_id: str
    role: str = "supports"


@dataclass
class Projection:
    """Ordered argument tree over shared claims; contains no source facts."""

    root_concept_id: str | None = None
    concepts: dict[str, Concept] = field(default_factory=dict)
    claim_links: list[ConceptClaimLink] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    user_context: str = ""
    mode: str = "plan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_concept_id": self.root_concept_id,
            "concepts": [asdict(item) for item in self.concepts.values()],
            "claim_links": [asdict(item) for item in self.claim_links],
            "pending": self.pending,
            "user_context": self.user_context,
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any], claim_ids: set[str]) -> "Projection":
        items = [Concept(**item) for item in value.get("concepts", [])]
        if len({item.id for item in items}) != len(items):
            raise ValueError("duplicate concept IDs")
        result = cls(
            root_concept_id=value.get("root_concept_id"),
            concepts={item.id: item for item in items},
            claim_links=[ConceptClaimLink(**item) for item in value.get("claim_links", [])],
            pending=list(value.get("pending", [])),
            user_context=value.get("user_context", ""),
            mode=value.get("mode", "argument"),
        )
        result.validate(claim_ids)
        return result

    def validate(self, claim_ids: set[str]) -> None:
        if self.mode not in {"plan", "argument"}:
            raise ValueError("invalid projection mode")
        if self.concepts:
            roots = [c.id for c in self.concepts.values() if c.parent_id is None]
            if roots != [self.root_concept_id]:
                raise ValueError("projection must have exactly one declared root")
        elif self.root_concept_id is not None:
            raise ValueError("missing root concept")
        for concept in self.concepts.values():
            if not concept.id or not concept.title.strip():
                raise ValueError("concept ID and title are required")
            seen: set[str] = set()
            cursor: str | None = concept.id
            while cursor is not None:
                if cursor in seen or cursor not in self.concepts:
                    raise ValueError("cycle or missing parent in concept tree")
                seen.add(cursor)
                cursor = self.concepts[cursor].parent_id
        links = set()
        assigned = set()
        for link in self.claim_links:
            if link.concept_id not in self.concepts or link.claim_id not in claim_ids:
                raise ValueError(
                    f"dangling concept/claim link: concept_id={link.concept_id!r}, claim_id={link.claim_id!r}"
                )
            if link.role not in {"supports", "qualifies", "contradicts"}:
                raise ValueError("invalid concept link role")
            key = (link.concept_id, link.claim_id, link.role)
            if key in links:
                raise ValueError("duplicate concept/claim link")
            links.add(key)
            assigned.add(link.claim_id)
        if len(set(self.pending)) != len(self.pending) or set(self.pending) != claim_ids - assigned:
            raise ValueError("pending must contain exactly the unassigned claims")
        # A takeaway needs an inspectable basis in its subtree. This checks
        # references, not semantic entailment (which still requires review).
        grounded = {link.concept_id for link in self.claim_links}
        for concept_id in list(grounded):
            parent = self.concepts[concept_id].parent_id
            while parent is not None:
                grounded.add(parent)
                parent = self.concepts[parent].parent_id
        if any(c.takeaway and c.id not in grounded for c in self.concepts.values()):
            raise ValueError("takeaway without linked claims in its subtree")

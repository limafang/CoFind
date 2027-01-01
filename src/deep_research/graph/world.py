from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..models import ClaimBlockInput, Plan
from .projection import Concept, ConceptClaimLink, Projection


from ..utils.text import stable_id, similarity
from ..utils.files import write_json
from .corpus import Corpus, SourceRecord, EvidenceRecord, ClaimRecord, ClaimEvidenceLink


class WorldGraph:
    """Evidence corpus plus a disposable projection; no persistent hierarchy."""

    def __init__(self, query: str):
        self.query = query
        self.corpus = Corpus()
        self.projection = Projection()
        self.rounds = 0

    @property
    def claims(self):
        return self.corpus.claims

    @claims.setter
    def claims(self, value):
        self.corpus.claims = value

    @property
    def evidence(self):
        return self.corpus.evidence

    @evidence.setter
    def evidence(self, value):
        self.corpus.evidence = value

    @property
    def sources(self):
        return self.corpus.sources

    @sources.setter
    def sources(self, value):
        self.corpus.sources = value

    def ensure_plan_concepts(self, plan: Plan) -> None:
        """A deterministic initial view; never overwrite an argument projection."""
        if self.projection.mode == "argument":
            return
        root_id = stable_id("concept", self.query)
        concepts = {root_id: Concept(root_id, self.query)}
        for goal in plan.goals:
            cid = stable_id("concept", goal.id)
            concepts[cid] = Concept(cid, goal.text, root_id)
        self.projection.root_concept_id = root_id
        self.projection.concepts = concepts
        self.projection.claim_links = [
            link for link in self.projection.claim_links if link.concept_id in concepts
        ]
        self._refresh_pending()

    def _refresh_pending(self) -> None:
        assigned = {link.claim_id for link in self.projection.claim_links}
        self.projection.pending = [cid for cid in self.claims if cid not in assigned]

    def _resolve_concept(self, goal_id: str, statement: str) -> str | None:
        direct = stable_id("concept", goal_id)
        if goal_id and self.projection.mode == "plan" and direct in self.projection.concepts:
            return direct
        ranked = sorted(
            (similarity(statement, concept.title), concept.id)
            for concept in self.projection.concepts.values()
            if concept.parent_id is not None
        )
        return ranked[-1][1] if ranked and ranked[-1][0] >= 0.18 else None

    def set_projection(self, value: dict[str, Any]) -> None:
        """Validate before replacing the view; corpus is never edited."""
        candidate = Projection.from_dict(value, set(self.claims))
        self.projection = candidate

    def reproject(self, plan: Plan) -> None:
        """Rebuild a deterministic plan view without changing corpus records."""
        self.projection = Projection()
        self.ensure_plan_concepts(plan)
        for claim in self.claims.values():
            concept_id = self._resolve_concept("", claim.statement)
            if concept_id:
                self.projection.claim_links.append(ConceptClaimLink(concept_id, claim.id))
        self._refresh_pending()

    def ingest(self, blocks: list[ClaimBlockInput], plan: Plan, round_no: int) -> dict[str, Any]:
        self.rounds = max(self.rounds, round_no)
        self.ensure_plan_concepts(plan)
        result = self.corpus.ingest(blocks, round_no)
        for block, claim_id in zip(blocks, result.pop("block_claim_ids")):
            concept_id = self._resolve_concept(block.goal_id, block.claim)
            if concept_id and self.projection.mode == "plan":
                link = ConceptClaimLink(concept_id, claim_id)
                if link not in self.projection.claim_links:
                    self.projection.claim_links.append(link)
        self.ensure_plan_concepts(plan)
        self._refresh_pending()
        result["pending"] = len(self.projection.pending)
        return result

    def summary(self, max_chars: int = 7000) -> dict[str, Any]:
        result = {
            "counts": {
                "claims": len(self.claims),
                "evidence": len(self.evidence),
                "sources": len(self.sources),
                "pending": len(self.projection.pending),
            },
            "concepts": [
                {"id": c.id, "title": c.title[:200], "parent_id": c.parent_id}
                for c in self.projection.concepts.values()
            ],
            "recent_claims": [
                {"id": c.id, "statement": c.statement, "evidence_count": len(c.evidence)}
                for c in list(self.claims.values())[-40:]
            ],
        }
        for key in ("recent_claims", "concepts"):
            while result[key] and len(json.dumps(result, ensure_ascii=False)) > max_chars:
                result[key].pop(0)
        if len(json.dumps(result, ensure_ascii=False)) > max_chars:
            raise ValueError("summary budget too small for counts")
        return result

    def compact_corpus(self) -> dict[str, Any]:
        """All claim identities and statements; evidence remains in full corpus.

        This reduces duplication, but is not a hard context-size bound.
        """
        return {
            "claims": [
                {
                    "id": c.id,
                    "statement": c.statement,
                    "evidence_relations": sorted({l.relation for l in c.evidence}),
                    "evidence_count": len(c.evidence),
                }
                for c in self.claims.values()
            ]
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 3,
            "query": self.query,
            "rounds": self.rounds,
            "corpus": {
                "claims": [asdict(item) for item in self.claims.values()],
                "evidence": [asdict(item) for item in self.evidence.values()],
                "sources": [asdict(item) for item in self.sources.values()],
            },
            "projection": self.projection.to_dict(),
        }

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "WorldGraph":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("schema_version") not in {2, 3}:
            raise ValueError(
                "legacy World Graph snapshots must be regenerated with schema_version 3"
            )
        graph = cls(str(value["query"]))
        graph.rounds = int(value.get("rounds", 0))
        corpus = value.get("corpus", {})
        graph.claims = {
            item["id"]: ClaimRecord(
                **{
                    **item,
                    "evidence": [ClaimEvidenceLink(**link) for link in item.get("evidence", [])],
                }
            )
            for item in corpus.get("claims", [])
        }
        graph.evidence = {item["id"]: EvidenceRecord(**item) for item in corpus.get("evidence", [])}
        graph.sources = {item["id"]: SourceRecord(**item) for item in corpus.get("sources", [])}
        projection = value.get("projection", {})
        if value["schema_version"] == 2:
            root = stable_id("concept", graph.query)
            concepts = [{"id": root, "title": graph.query}]
            concepts.extend(
                {"id": r["id"], "title": r["label"], "parent_id": root}
                for r in projection.get("regions", [])
            )
            links = [
                {"concept_id": rid, "claim_id": cid, "role": "supports"}
                for cid, rid in projection.get("assignment", {}).items()
            ]
            assigned = {link["claim_id"] for link in links}
            projection = {
                "root_concept_id": root,
                "concepts": concepts,
                "claim_links": links,
                "pending": [cid for cid in graph.claims if cid not in assigned],
                "mode": "argument",
            }
        graph.set_projection(projection)
        return graph

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
from ..models import ClaimBlockInput
from ..utils.text import stable_id, similarity
from ..utils.urls import canonical_url


@dataclass
class SourceRecord:
    id: str
    url: str
    title: str
    publisher: str
    created_round: int


@dataclass
class EvidenceRecord:
    id: str
    content: str
    source_id: str | None
    locator: str
    created_round: int


@dataclass
class ClaimEvidenceLink:
    evidence_id: str
    relation: str


@dataclass
class ClaimRecord:
    id: str
    statement: str
    evidence: list[ClaimEvidenceLink]
    created_round: int
    synthesis: str = ""


class Corpus:
    """Stable evidence store. Ingestion never reads a plan or user projection."""

    def __init__(self):
        self.claims: dict[str, ClaimRecord] = {}
        self.evidence: dict[str, EvidenceRecord] = {}
        self.sources: dict[str, SourceRecord] = {}

    def _resolve_claim(self, statement: str) -> str | None:
        ranked = sorted(
            ((similarity(statement, claim.statement), claim.id) for claim in self.claims.values()),
            reverse=True,
        )
        return ranked[0][1] if ranked and ranked[0][0] >= 0.88 else None

    def ingest(self, blocks: list[ClaimBlockInput], round_no: int) -> dict[str, Any]:
        added_claims = 0
        added_evidence = 0
        merged_claims: list[str] = []
        duplicate_evidence: list[str] = []

        block_claim_ids = []
        for block in blocks:
            claim_id = self._resolve_claim(block.claim)
            if claim_id:
                merged_claims.append(block.claim)
                claim = self.claims[claim_id]
                if block.synthesis and not claim.synthesis:
                    claim.synthesis = block.synthesis
            else:
                claim_id = stable_id("claim", block.claim)
                claim = ClaimRecord(
                    claim_id, block.claim.strip(), [], round_no, block.synthesis.strip()
                )
                self.claims[claim_id] = claim
                added_claims += 1

            for item in block.evidence:
                source_id: str | None = None
                if item.source_url:
                    url = canonical_url(item.source_url)
                    source_id = stable_id("source", url)
                    if source_id not in self.sources:
                        self.sources[source_id] = SourceRecord(
                            source_id, url, item.source_title or url, item.publisher, round_no
                        )
                duplicate_id = next(
                    (
                        record.id
                        for record in self.evidence.values()
                        if record.source_id == source_id
                        and similarity(record.content, item.content) >= 0.92
                    ),
                    None,
                )
                if duplicate_id:
                    duplicate_evidence.append(item.content)
                    if not any(
                        link.evidence_id == duplicate_id and link.relation == item.relation
                        for link in claim.evidence
                    ):
                        claim.evidence.append(ClaimEvidenceLink(duplicate_id, item.relation))
                    continue
                evidence_id = stable_id("evidence", item.content + (source_id or "unsourced"))
                self.evidence[evidence_id] = EvidenceRecord(
                    evidence_id, item.content.strip(), source_id, item.locator, round_no
                )
                claim.evidence.append(ClaimEvidenceLink(evidence_id, item.relation))
                added_evidence += 1

            block_claim_ids.append(claim_id)
        return {
            "added_claims": added_claims,
            "merged_claims": merged_claims,
            "added_evidence": added_evidence,
            "duplicate_evidence": duplicate_evidence,
            "block_claim_ids": block_claim_ids,
        }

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

    def to_dict(self):
        return {
            "claims": [asdict(item) for item in self.claims.values()],
            "evidence": [asdict(item) for item in self.evidence.values()],
            "sources": [asdict(item) for item in self.sources.values()],
        }

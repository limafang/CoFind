"""Existing coverage rules, kept separate from evidence storage and stop policy."""

from __future__ import annotations
from typing import Any
from ..models import Plan
from ..utils.text import stable_id, similarity


def feedback(
    graph, plan: Plan, ingest_result: dict[str, Any], unresolved: list[str] | None = None
) -> dict[str, Any]:
    # Research task coverage is separate from the user's argument outline.
    covered, gaps = [], []
    for goal in plan.goals:
        cid = stable_id("concept", goal.id)
        matched = any(link.concept_id == cid for link in graph.projection.claim_links)
        if graph.projection.mode == "argument":
            matched = any(similarity(goal.text, c.statement) >= 0.18 for c in graph.claims.values())
        (covered if matched else gaps).append(goal.text)
    return {
        "covered": covered,
        "gaps": gaps,
        "duplicates": list(ingest_result.get("duplicate_evidence", [])),
        "merged_claims": list(ingest_result.get("merged_claims", [])),
        "pending": len(graph.projection.pending),
        "unresolved": list(unresolved or []),
        "conflicts": [],
    }


def plan_diagnostic(
    graph, plan: Plan, ingest_result: dict[str, Any], unresolved: list[str] | None = None
) -> dict[str, Any]:
    """Return compact, deterministic coverage facts for the next round."""
    goals = []
    for goal in plan.goals:
        concept_id = stable_id("concept", goal.id)
        claim_ids = {
            link.claim_id for link in graph.projection.claim_links if link.concept_id == concept_id
        }
        claims = [graph.claims[cid] for cid in claim_ids if cid in graph.claims]
        goals.append(
            {
                "goal_id": goal.id,
                "text": goal.text,
                "status": goal.status,
                "claim_count": len(claims),
                "evidence_count": sum(len(claim.evidence) for claim in claims),
                "source_count": len(
                    {
                        graph.evidence[link.evidence_id].source_id
                        for claim in claims
                        for link in claim.evidence
                        if link.evidence_id in graph.evidence
                        and graph.evidence[link.evidence_id].source_id
                    }
                ),
                "new_claim_count": sum(claim.created_round == graph.rounds for claim in claims),
                "new_evidence_count": sum(
                    sum(
                        graph.evidence[link.evidence_id].created_round == graph.rounds
                        for link in claim.evidence
                        if link.evidence_id in graph.evidence
                    )
                    for claim in claims
                ),
            }
        )
    return {
        "plan_status": plan.status,
        "goal_count": len(plan.goals),
        "goals": goals,
        "total_claims": len(graph.claims),
        "total_evidence": len(graph.evidence),
        "total_sources": len(graph.sources),
        "new_claims_this_round": ingest_result.get("added_claims", 0),
        "new_evidence_this_round": ingest_result.get("added_evidence", 0),
        "unresolved_count": len(unresolved or []),
        "pending_count": len(graph.projection.pending),
    }

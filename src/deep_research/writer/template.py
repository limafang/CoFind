from .base import BaseWriter, ReportResult


def render_template(query, plan, graph, termination):
    """Write a deterministic, complete fallback report."""
    lines = [
        "# Deep Research Report",
        "",
        f"**Query:** {query}",
        "",
        f"**Termination:** {termination}",
        "",
        "## Plan",
        "",
    ]
    lines.extend(f"- `{goal.status}` {goal.text}" for goal in plan.goals)
    lines.extend(["", "## Research View", ""])

    def render_concept(concept_id: str, depth: int) -> None:
        concept = graph.projection.concepts[concept_id]
        lines.append("#" * min(depth, 6) + " " + concept.title)
        if concept.takeaway:
            lines.extend(["", concept.takeaway, ""])
        for link in graph.projection.claim_links:
            if link.concept_id != concept_id:
                continue
            claim = graph.claims[link.claim_id]
            lines.append(f"- **{link.role}:** {claim.statement}")
            for evidence_link in claim.evidence:
                item = graph.evidence[evidence_link.evidence_id]
                lines.append(f"  - **{evidence_link.relation}:** {item.content}")
                source = graph.sources.get(item.source_id)
                if source:
                    lines.append(f"    - Source: [{source.title}]({source.url}) — {item.locator}")
        for child in graph.projection.concepts.values():
            if child.parent_id == concept_id:
                render_concept(child.id, depth + 1)

    if graph.projection.root_concept_id:
        render_concept(graph.projection.root_concept_id, 3)
    if graph.projection.pending:
        lines.extend(["", "## Outside the current argument", ""])
        lines.extend("- " + graph.claims[cid].statement for cid in graph.projection.pending)
    return "\n".join(lines) + "\n"


class TemplateWriter(BaseWriter):
    def write(self, request):
        return ReportResult(
            render_template(request.query, request.plan, request.graph, request.termination)
        )

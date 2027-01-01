from .factor_status import EXCLUDED_FROM_ASK, normalize_status

"""Opt-in node experiment: explicit user prerequisites, unchanged Ask scoring."""
from .plan_graph import graph_batch, compare_graphs

DRAW = """
Additional graph field required: "prerequisites": [{"axis_id":"existing factor id",
"blocked_concepts":[0],"reason":"why actual-user confirmation matters",
"branches":[{"answer_condition":"factor value/condition", "next_research":"concrete external check or recommendation consequence"}]}].
List ALL genuinely material prerequisites not already confirmed in actual answers;
there is no top-k or numeric prerequisite limit. Check every existing concept for
user-factor dependencies that change applicability, feasible actions or evidence
relevance. Merge repeated dependencies under one factor ID, retaining affected concept
indices. Do not drop a prerequisite because other factors appear more important.
Do not list every factor indiscriminately: each entry must identify a concrete affected
concept and distinct conditional consequences. Mentioning a factor is not by itself
evidence that it blocks action. This is a dependency inventory, not a ranking of what
to ask immediately.
These are unresolved for the ACTUAL user even when this hypothetical sample supplies
one possible value. Identify which concept indices depend on them. Give 2-4 distinct
conditional consequences only when justified. Include prerequisites common to many
samples, not only differences between graph titles. The graph itself must remain
conditional on its hypothetical state. Do not invent uncertainty or external facts;
do not mark every mentioned factor as blocking. Empty prerequisites is valid.
"""
COMPARE = """
Graphs carry explicit prerequisites. Candidate sources include both differences
between state-conditioned research directions and unresolved prerequisites shared by
multiple graphs. Shared mention alone has NO extra utility. For a shared prerequisite,
inspect its conditional consequences under each supplied sample: use those concrete
state-conditioned next actions for future_options/states.future, not the common text
"ask/confirm this factor". If answers would not change actions, do not fabricate a
partition or positive gain. Existing role/future scoring and fixed question cost stay
unchanged. Only ask actual-user conditions that are answerable now. Factor_status
Confirmed, irrelevant, and unavailable factors are excluded; unresolved factors compete via rho. Candidates should refer to
concrete graph dependencies. No separate frequency or blocker-count score.
"""


class _PromptExtension:
    def __init__(self, model, instruction):
        self.model, self.instruction = model, instruction
        self.observer = getattr(model, "observer", None)

    def run(self, prompt):
        return self.model.run(prompt + "\n" + self.instruction)


def validate_prerequisites(graph, axis_ids):
    items = graph.get("prerequisites")
    if not isinstance(items, list):
        raise ValueError("expected explicit prerequisite list")
    seen = set()
    for item in items:
        axis = item.get("axis_id")
        if axis not in axis_ids or axis in seen:
            raise ValueError("unknown or repeated prerequisite axis")
        seen.add(axis)
        nodes = item.get("blocked_concepts")
        if (
            not isinstance(nodes, list)
            or not nodes
            or any(type(i) is not int or not 0 <= i < len(graph["concepts"]) for i in nodes)
        ):
            raise ValueError("invalid prerequisite concept reference")
        if not isinstance(item.get("reason"), str) or not item["reason"].strip():
            raise ValueError("prerequisite needs justification")
        branches = item.get("branches")
        if not isinstance(branches, list) or not 2 <= len(branches) <= 4:
            raise ValueError("prerequisite needs conditional consequences")
        for b in branches:
            if any(
                not isinstance(b.get(k), str) or not b[k].strip()
                for k in ["answer_condition", "next_research"]
            ):
                raise ValueError("invalid conditional consequence")
    return graph


def prerequisite_graph_batch(
    model, query, plan, belief, samples, *, context="", history=(), workers=6
):
    bundle = graph_batch(
        _PromptExtension(model, DRAW),
        query,
        plan,
        belief,
        samples,
        context=context,
        history=history,
        workers=workers,
        user_factors=True,
    )
    ids = {a.id for a in belief.axes}
    for graph in bundle["graphs"].values():
        validate_prerequisites(graph, ids)
    return bundle


def compare_prerequisites(model, bundle, belief, samples, **kwargs):
    return compare_graphs(_PromptExtension(model, COMPARE), bundle, belief, samples, **kwargs)


COMBINED_CANDIDATES = """
For this candidate-pool experiment, override any earlier two-candidate limit: return
up to THREE candidates, all subject to the SAME existing scoring and fixed per-question
cost. Generate different-sized coherent subsets from the full prerequisite inventory and
state-dependent research differences. Shared factors can occur in multiple candidates,
but there is NO universal mandatory prefix. Do not copy the entire dependency inventory
into every question. Prefer meaningful alternatives in scope and requested information,
not just paraphrases. Keep all candidate questions grounded in current user state.
These are alternative wordings to choose between, not three mandatory questions.
Do not invent a candidate to fill a slot. Shared prerequisites are NOT mandatory and
receive no frequency/coverage bonus. Allow overlapping factor coverage across candidates.
The combined wording must explicitly ask each labelled factor, permit separate/partial
answers, and not assume independent attributes always vary together. Its outcomes must
reflect only information actually supplied; do not sum the component gains or force a
winning score. Preserve residual research differences under partial/uncertain answers.
Choose the main axis honestly, not whichever has the highest rho. Only resolved/irrelevant factors are filtered. Use rho and VOI for unresolved factors.
"""


def compare_combined_prerequisites(model, bundle, belief, samples, **kwargs):
    return compare_graphs(
        _PromptExtension(model, COMPARE + COMBINED_CANDIDATES), bundle, belief, samples, **kwargs
    )


def common_prerequisites(bundle, samples, factor_status):
    """Strict all-positive-mass support intersection; never infer askability."""
    sets = [
        {p["axis_id"] for p in bundle["graphs"][s.id].get("prerequisites", [])}
        for s in samples
        if s.weight > 0
    ]
    shared = set.intersection(*sets) if sets else set()
    return sorted(
        a
        for a in shared
        if normalize_status(factor_status.get(a, {}).get("state", "askable"))
        not in EXCLUDED_FROM_ASK
    )


def compare_common_prefix(model, bundle, belief, samples, **kwargs):
    import json

    common = common_prerequisites(bundle, samples, kwargs.get("factor_status") or {})
    if not common:
        return compare_prerequisites(model, bundle, belief, samples, **kwargs)
    instruction = """
This experiment OVERRIDES earlier candidate-pool construction instructions.
The COMMON PREFIX factors below must be explicitly asked in EVERY candidate. Generate
one common-only baseline C and up to two coherent alternatives C+A, C+B, where A/B
are useful additional state-disagreement clarifications. Never return A or B alone.
At most THREE candidates, overriding any earlier two-candidate limit. These are
alternative complete utterances, not questions all asked in one turn. Use short,
separately answerable clauses, permitting partial answers and uncertainty. Keep the
common clauses identical across candidates, then append the optional clauses.
axis_ids must include every common factor and only factors explicitly requested.
Use the first common factor as axis_id in ALL candidates to hold the existing rho
proxy constant. Include a candidate whose axis_ids exactly equals the common list.
Do not inflate gains for common-factor frequency or sum constituent gains. Evaluate
the whole question once through the existing answer partition, preserving differences
that remain after partial answers. Do not force a combined candidate to win. Common
content can be asked alone if extras add no useful distinction. Fixed cost unchanged.
No hypothesis is an actual user fact. Do not re-ask confirmed facts; deferred factors still compete through rho and VOI.
COMMON PREFIX: """ + json.dumps(common)
    result = compare_graphs(
        _PromptExtension(model, COMPARE + instruction), bundle, belief, samples, **kwargs
    )
    catalog = result.get("catalog", [])
    if not catalog or not any(
        set(i.get("axis_ids", [i["axis_id"]])) == set(common) for i in catalog
    ):
        raise ValueError("common-only candidate missing")
    for issue in catalog:
        if (
            not set(common) <= set(issue.get("axis_ids", [issue["axis_id"]]))
            or issue["axis_id"] != common[0]
        ):
            raise ValueError("candidate omitted common prefix or changed rho anchor")
    result["common_prefix_axes"] = common
    return result

"""Small conditional research views: one sampled state, not all possible branches."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
import hashlib
import json
import re

from .decision_views import validate_view
from .reference_repair import repair_parent_references
from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..prompts.output_examples import COMPACT_GRAPH_EXAMPLE


INSTRUCTION = (
    """Construct a compact research view CONDITIONAL ON the supplied user
state, using the shared task, research progress and findings. Show what becomes central,
conditional, background or unnecessary, and what external check is worth doing next.
Use concise concept titles and meaningful parent links, not a copy of the task outline.

Confirmed actual facts/requirements constrain every state. Actual indecision does NOT
cancel the sampled condition: assume that condition for this view, without asserting
it as biography. Do not return to comparing every possible user state in each graph.
An external fact missing from the evidence remains conditional; do not invent it.
Only supplied findings are evidence; plan completion alone is not verification.

Return only JSON {"concepts":[{"title":"short research concept", "parent":null,
"factor_ids":["existing factor ID"]}], "next_research":["concrete external check"]}.
parent is a zero-based concept index or null; multiple roots are allowed, no cycles.
Usually 6-12 concise concepts and up to3 next checks; empty next_research is valid.
Attach only factors that materially change the concept's role or research consequence;
factor_ids may be empty. This is not a factor checklist or a ranking of questions.
Keep important applicability conditions, including shared prerequisites, visible in
the relevant concepts. Explain their effect under THIS sample only. No per-factor
reasons, all-answer branch lists, user questions, evidence inventories or report prose.
If the states truly imply the same research, preserve that agreement; do not fabricate
differences through wording or layout.
"""
    + COMPACT_GRAPH_EXAMPLE
)


def canonical_factor_references(graph, axis_ids):
    """Resolve only unique numbered ID stems, never semantic/partial-name guesses."""
    aliases = {}
    for identifier in axis_ids:
        match = re.fullmatch(r"([A-Za-z]+\d+)_.+", identifier)
        if match:
            aliases.setdefault(match[1], []).append(identifier)
    result = deepcopy(graph)
    changes = {}
    if not isinstance(result, dict) or not isinstance(result.get("concepts"), list):
        return result, changes
    for node in result["concepts"]:
        if not isinstance(node, dict) or not isinstance(node.get("factor_ids"), list):
            continue
        resolved = []
        for identifier in node["factor_ids"]:
            candidates = aliases.get(identifier, []) if isinstance(identifier, str) else []
            if isinstance(identifier, str) and identifier not in axis_ids and len(candidates) == 1:
                changes[identifier] = candidates[0]
                identifier = candidates[0]
            resolved.append(identifier)
        node["factor_ids"] = resolved
    return result, changes


def validate_compact_graph(graph, axis_ids):
    # Missing optional suggestions mean none were emitted, not evidence completion.
    # The researcher/plan retain their own obligations and stopping checks.
    if isinstance(graph, dict) and set(graph) == {"concepts"}:
        graph = {**deepcopy(graph), "next_research": []}
    if not isinstance(graph, dict) or set(graph) != {"concepts", "next_research"}:
        raise ValueError("compact graph needs only concepts and next_research")
    validate_view({"concepts": graph["concepts"], "treatments": []}, [], max_concepts=None)
    for node in graph["concepts"]:
        if set(node) != {"title", "parent", "factor_ids"}:
            raise ValueError("compact concept needs title, parent and factor_ids only")
        factors = node["factor_ids"]
        if (
            not isinstance(factors, list)
            or any(not isinstance(f, str) for f in factors)
            or len(set(factors)) != len(factors)
            or not set(factors) <= axis_ids
        ):
            raise ValueError("unknown or duplicate compact concept factors")
    future = graph["next_research"]
    if (
        not isinstance(future, list)
        or len(future) > 3
        or any(not isinstance(s, str) or not s.strip() for s in future)
    ):
        raise ValueError("compact graph needs up to3 concrete next checks")
    return graph


def compact_graph_batch(
    model,
    query,
    plan,
    belief,
    samples,
    *,
    context="",
    history=(),
    factor_status=None,
    workers=6,
    cache=None,
):
    axes = belief.estimation_parameters()["axes"]
    definitions = [{k: v for k, v in a.items() if k != "rho"} for a in axes]
    shared = dict(
        query=query,
        plan=plan,
        public_context=context,
        actual_answers=list(history),
        factor_definitions=definitions,
        factor_status=factor_status or {},
    )
    prefix = (
        INSTRUCTION
        + "\nSHARED RESEARCH STATE\n"
        + json.dumps(shared, ensure_ascii=False, sort_keys=True)
    )
    prompts = [
        prefix
        + "\nCONDITIONAL USER STATE\n"
        + json.dumps(s.preferences, ensure_ascii=False, sort_keys=True)
        for s in samples
    ]
    keys = [hashlib.sha256(p.encode()).hexdigest() for p in prompts]
    saved = cache if cache is not None else {}
    missing = dict((key, prompt) for key, prompt in zip(keys, prompts) if key not in saved)
    axis_ids = {a["id"] for a in axes}

    def draw(key, prompt):
        with action_scope(
            getattr(model, "observer", None),
            "plan_graph.draw",
            prompt_version="compact-conditional-view.v1",
        ):
            text = model.run(prompt)
            try:
                raw = extract_json(text, observer=getattr(model, "observer", None))
            except ValueError:
                # Keep all successful sibling graphs; retry only this invalid
                # serialization once, with the same prompt and no changed inputs.
                if getattr(model, "observer", None):
                    model.observer.emit(
                        "plan_graph.serialization_retry",
                        "Retry one invalid conditional graph; successful siblings retained",
                    )
                raw = extract_json(model.run(prompt), observer=getattr(model, "observer", None))
            # Same bounded reference repair as the original graph path. It edits
            # only invalid parent indices, preserving titles/factors/next checks.
            raw, aliases = canonical_factor_references(raw, axis_ids)
            if aliases and getattr(model, "observer", None):
                model.observer.emit(
                    "plan_graph.factor_ids.canonicalized",
                    "Resolved unique numbered factor ID stems without a model call",
                    aliases=aliases,
                )
            graph = validate_compact_graph(repair_parent_references(model, raw), axis_ids)
            return key, graph

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(copy_context().run, draw, key, prompt) for key, prompt in missing.items()
        ]
        # Wait for every concurrent request so failures/usage remain auditable.
        errors = []
        for future in futures:
            try:
                key, graph = future.result()
                saved[key] = graph
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
    return dict(
        graphs={s.id: deepcopy(saved[key]) for s, key in zip(samples, keys)},
        personas={
            s.id: json.dumps(dict(public_context=context), ensure_ascii=False) for s in samples
        },
        cache=dict(
            state_count=len(samples),
            unique_inputs=len(set(keys)),
            model_draw_calls=len(missing),
            reused_states=len(samples) - len(missing),
            policy="exact compact prompt identity",
        ),
    )

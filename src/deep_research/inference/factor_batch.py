from .factor_status import EXCLUDED_FROM_ASK, normalize_status

"""Experimental factor-wise VOI gate and mechanical batch question assembly.

Reuses frozen decision geometry with saved or rule-rendered questions. No model calls,
combination search, primary-axis approximation, or claim of additive batch value.
Not enabled in the live workflow by default.
"""
import math
import json

from .decision_views import score_views
from .factor_values import is_unresolved_placeholder


def canonical_decision_factors(raw, axis_ids):
    """Apply the same exact numbered-ID compatibility rule at comparison output."""
    from copy import deepcopy
    from .compact_graphs import canonical_factor_references

    result = deepcopy(raw)
    rows = result.get("decisions", [])
    if isinstance(rows, list):
        graph, aliases = canonical_factor_references({"concepts": rows}, axis_ids)
        result["decisions"] = graph["concepts"]
    else:
        aliases = {}
    for row in result.get("excluded_factors", []):
        graph, changed = canonical_factor_references(
            {"concepts": [{"factor_ids": [row.get("axis_id")]}]}, axis_ids
        )
        row["axis_id"] = graph["concepts"][0]["factor_ids"][0]
        aliases.update(changed)
    return result, aliases


def compare_factor_batch(
    model,
    bundle,
    belief,
    samples,
    *,
    query="",
    history=(),
    factor_status=None,
    conditions=(),
    threshold=0.20,
    shown_findings=(),
    allow_geometry_repair=False,
    question_style="template",
):
    """Live adapter: extract geometry once, then score/render factors in code."""
    if question_style not in ("elicitation", "template"):
        raise ValueError("unknown question style")
    from .fixed_decisions import DECISIONS, decision_matrix, canonical_decision_options
    from ..utils.json import extract_json
    from ..utils.trace import action_scope

    axes = belief.estimation_parameters()["axes"]
    payload = dict(
        query=query,
        history=list(history),
        axes=axes,
        shown_findings=list(shown_findings),
        factor_status=factor_status,
        states=[
            dict(sample=i, weight=s.weight, factors=s.preferences, graph=bundle["graphs"][s.id])
            for i, s in enumerate(samples)
        ],
    )
    if samples:
        payload["public_context"] = json.loads(bundle["personas"][samples[0].id]).get(
            "public_context", ""
        )
    prompt = DECISIONS + "\n" + json.dumps(payload, ensure_ascii=False)
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.decisions",
        prompt_version="factor-batch.decisions.v1",
    ):
        raw = extract_json(model.run(prompt))
    raw, aliases = canonical_decision_factors(raw, {a["id"] for a in axes})
    raw, option_aliases = canonical_decision_options(raw)
    if option_aliases and getattr(model, "observer", None):
        model.observer.emit(
            "plan_graph.decision_options.canonicalized",
            "Merged identical decision action strings and remapped option indices",
            aliases=option_aliases,
        )
    if aliases and getattr(model, "observer", None):
        model.observer.emit(
            "plan_graph.decision_factor_ids.canonicalized",
            "Resolved unique numbered decision factor ID stems without a model call",
            aliases=aliases,
        )
    space = {**raw, "decisions": [d for d in raw.get("decisions", []) if d.get("factor_ids") != []]}
    try:
        matrix = decision_matrix(space, bundle, samples, {a["id"] for a in axes})
    except ValueError:
        if not allow_geometry_repair:
            raise
        from .decision_repair import (
            invalid_decision_samples,
            repair_decision_samples,
            repair_decision_metadata,
        )

        if invalid_decision_samples(raw, samples):
            raw = repair_decision_samples(model, raw, bundle, samples)
        else:
            raw = repair_decision_metadata(model, raw, bundle, samples, axes)
        space = {
            **raw,
            "decisions": [d for d in raw.get("decisions", []) if d.get("factor_ids") != []],
        }
        matrix = decision_matrix(space, bundle, samples, {a["id"] for a in axes})
    saved = {c["id"]: c for c in conditions}
    current = []
    for axis in axes:
        old = saved.get(axis["id"], {})
        # New/redefined factors use their own plain definition, not a stale label.
        label = old.get("display_name") if old.get("description") == axis["description"] else None
        label = label or axis["description"].split("]", 1)[-1].strip()
        condition = dict(
            id=axis["id"],
            display_name=label,
            values=list(dict.fromkeys(s.preferences[axis["id"]] for s in samples)),
        )
        if old.get("description") == axis["description"] and old.get("elicitation_question"):
            condition["elicitation_question"] = old["elicitation_question"]
        current.append(condition)
    rows = [dict(id=s.id, weight=s.weight, preferences=s.preferences) for s in samples]
    result = assess_factor_batch(
        current,
        axes,
        rows,
        matrix,
        factor_status=factor_status,
        threshold=threshold,
        question_style=question_style,
    )
    total = sum(s.weight for s in samples)
    weights = {s.id: s.weight / total for s in samples}
    prior = sum(weights[i] * weights[j] * matrix[i][j] for i in weights for j in weights)
    best_margin = max(
        (s["net_gain"] for s in result["question_scores"] if s["selected"]), default=0.0
    )
    result.update(
        prior_dispersion=prior,
        pair_distances=matrix,
        weights=weights,
        raw_decision_space=raw,
        decision_space=space,
        current_conditions=current,
        batch_gate_margin=best_margin,
        catalog=[],
        views={},
        selected_issue=None,
        answers={
            s.id: json.dumps(
                {a: s.preferences[a] for a in result["selected_axis_ids"]}, ensure_ascii=False
            )
            for s in samples
        },
    )
    return result


def assess_factor_batch(
    conditions,
    axes,
    samples,
    matrix,
    *,
    factor_status=None,
    threshold=0.02,
    question_style="elicitation",
):
    """Ask up to four factors ranked by rho-adjusted marginal gain above threshold.

    Each factor partitions the same finite joint-state support by its named value.
    Consequently correlations can exaggerate its apparent downstream information value.
    The batch has no estimated joint VOI; marginal scores must never be summed.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if question_style not in ("elicitation", "template"):
        raise ValueError("unknown question style")
    definitions = {c["id"]: c for c in conditions}
    rhos = {a["id"]: a["rho"] for a in axes}
    if len(definitions) != len(conditions) or set(definitions) != set(rhos):
        raise ValueError("factor definitions must cover axes exactly once")
    if not samples or len({s["id"] for s in samples}) != len(samples):
        raise ValueError("samples need distinct IDs")
    if factor_status is not None and set(factor_status) != set(rhos):
        raise ValueError("factor status must cover axes exactly")
    scores, excluded = [], []
    weights = {s["id"]: s["weight"] for s in samples}
    for axis, condition in definitions.items():
        state = normalize_status((factor_status or {}).get(axis, {}).get("state", "askable"))
        if state in EXCLUDED_FROM_ASK:
            excluded.append({"axis_id": axis, "state": state})
            continue
        if question_style == "template" or not condition.get("elicitation_question"):
            # A definition-time readable label can clarify the factor's meaning;
            # no per-round question generation or private sample values are used.
            label = condition.get("display_name", axis.replace("_", " ").replace("-", " "))
            if not isinstance(label, str) or not label.strip():
                raise ValueError("display name must be nonempty text")
            question = (
                f"Regarding {label}, what is your situation, and do you have "
                "any specific needs or constraints?"
            )
        else:
            question = condition["elicitation_question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("factor needs a reusable elicitation question")
        values = [s["preferences"][axis] for s in samples]
        if any(v not in condition["values"] for v in values):
            raise ValueError("sample value outside frozen factor domain")
        labels = list(dict.fromkeys(values))
        issue = dict(
            axis_id=axis,
            axis_ids=[axis],
            question=question,
            answers=labels,
            future_options=["unresolved", "resolved"],
        )
        views = {
            s["id"]: {
                "concepts": [{"title": "Frozen geometry adapter", "parent": None}],
                "treatments": [
                    dict(
                        issue=0,
                        answer=labels.index(value),
                        role="condition",
                        future=0,
                        reason="Factor value partition only",
                    )
                ],
            }
            for s, value in zip(samples, values)
        }
        result = score_views(
            views,
            weights,
            [issue],
            rhos,
            cost=threshold,
            distance_matrix=matrix,
            uninformative_answers={
                0: [i for i, value in enumerate(labels) if is_unresolved_placeholder(value)]
            },
        )
        score = {
            **result["question_scores"][0],
            "axis_id": axis,
            "selected": result["question_scores"][0]["expected_gain"] > threshold,
            "sample_value_count": len(labels),
        }
        scores.append(score)
    # Stable ties preserve inventory order. Capped factors remain unresolved.
    eligible = [s for s in scores if s["selected"]]
    selected = sorted(eligible, key=lambda s: -s["expected_gain"])[:4]
    selected_ids = {s["axis_id"] for s in selected}
    for score in scores:
        score["eligible_before_cap"] = score["selected"]
        score["selected"] = score["axis_id"] in selected_ids
        score["omitted_by_top4_cap"] = score["eligible_before_cap"] and not score["selected"]
    question = None
    if selected:
        question = (
            "Please answer the items you can currently clarify; approximate answers "
            "are fine. You may skip an item or say you are unsure.\n"
            + "\n".join(f"{i}. {s['question']}" for i, s in enumerate(selected, 1))
        )
    return dict(
        version="factor-batch.v1",
        action="ask" if selected else "research",
        threshold=threshold,
        question=question,
        question_style=question_style,
        per_message_question_cap=4,
        selection_rule="expected_gain descending; stable ties",
        selected_axis_ids=[s["axis_id"] for s in selected],
        question_scores=scores,
        excluded=excluded,
        joint_batch_value=None,
        assumptions=[
            "rho-adjusted marginal gains over frozen decision distance",
            "threshold applied independently; no batch gain summation",
            "finite joint-state correlations can inflate factor value",
            "explicit missing-answer labels retain the full prior, not a joint-state partition",
            "resolved factors archived by caller, never deleted here",
        ],
    )

"""Semantic rule-table cache plus independent local-integration result cache."""

import json
from copy import deepcopy
from .validator import build_slim_prompt_payload
from .scoring import compute, prune_redundant_rules
from .repair import generate_validated
from .schema import RuleValidationError
from ..factor_status import conditional_assumptions
from ...prompts.decision_rules import RULES_PROMPT
from ...utils.json import extract_json
from ...utils.trace import action_scope


def parse_compact(response):
    table = extract_json(response)
    if isinstance(table, dict) and isinstance(table.get("decisions"), list):
        table["decisions"] = table["decisions"][:12]
        for i, decision in enumerate(table["decisions"], 1):
            if isinstance(decision, dict):
                decision.setdefault("id", f"d{i}")
    return table


def _generate_rules(model, slim, integrate, factors):
    def call(text, retry):
        action = "plan_graph.decisions" if retry == 0 else "plan_graph.rule_schema_repair"
        if retry == 2:
            text += (
                "\nFinal repair: use one or two factor domains in depends_on order. Match map "
                "dimensions to their option counts and use only 0-based action indices. "
                "Return the complete corrected JSON table."
            )
        with action_scope(
            getattr(model.model, "observer", None),
            action,
            prompt_version="decision-rules.general-two-examples.v1",
        ):
            return model.model.run(text)

    prompt = RULES_PROMPT + "\n" + json.dumps(slim, ensure_ascii=False)

    def evaluate(table):
        try:
            result = integrate(table, check_dead_rules=False)
        except RuleValidationError:
            decisions = table.get("decisions")
            if not isinstance(decisions, list) or len(decisions) < 2:
                raise
            # Reuse the same validator, keeping the original IDs and order.
            kept, dropped = [], {}
            for index, decision in enumerate(decisions):
                try:
                    result = integrate(
                        dict(table, decisions=kept + [decision]), check_dead_rules=False
                    )
                except RuleValidationError as error:
                    dropped[index] = error.errors
                else:
                    kept.append(decision)
            if not kept:
                raise
            result["dropped_decisions"] = dropped
        cleaned = prune_redundant_rules(result["normalized_rules"], factors, lossless_only=True)
        if cleaned is not None:
            result.update(integrate(cleaned, check_dead_rules=False))
        return result

    result = generate_validated(call, prompt, parse_compact, evaluate)
    result["rule_table_source"] = "full"
    return result


def score(model, belief):
    factors = belief.factors
    mode = model.rule_voi_agg
    threshold = model.factor_batch_threshold
    metric, rho_min = model.rule_voi_metric, model.rule_rho_min
    slim = build_slim_prompt_payload(
        dict(
            query=model.query,
            public_context=model.public_context,
            current_plan=getattr(model, "plan", None),
            history=[
                dict(question=o["question"], answer=o["text"])
                for o in belief.observations
                if o.get("kind") == "answer"
            ],
            findings=[
                dict(id=c["id"], statement=c["statement"])
                for c in (model._assessment_corpus or {}).get("claims", [])
            ],
            factors=factors,
        )
    )
    cooldown = sorted(getattr(model, "_ask_cooldown", ()))

    def integrate(table, *, check_dead_rules=False, posterior=None):
        return compute(
            table,
            factors,
            mode,
            threshold,
            cooldown=cooldown,
            metric=metric,
            rho_min=rho_min,
            check_dead_rules=check_dead_rules,
            posterior=posterior,
        )

    cap = 6
    # Reuse a decision and its label until genuinely new findings arrive.
    from .reuse import resolve, dispatch

    raw, cached, tags = resolve(
        model,
        slim,
        factors,
        lambda: _generate_rules(model, slim, integrate, factors),
        lambda table, posterior: integrate(table, posterior=posterior),
    )
    from .impact import choose

    proposal, gains = choose(model, raw, factors, cap, tags, threshold)
    schedule = dispatch(
        raw,
        threshold,
        getattr(model, "_consecutive_asks", 0),
        getattr(model, "_research_covered", set()),
    )
    raw["schedule"] = schedule
    ids = proposal if schedule["action"] == "ask" else []
    defs = {f["id"]: f for f in factors}
    rows = []
    dispersion_name = "0–1 Bayes error" if metric == "evpi" else "Gini impurity"
    priors = {d["id"]: d["prior_dispersion"] for d in raw["decision_priors"]}
    for r in raw["factor_scores"]:
        fid = r["factor_id"]
        rows.append(
            dict(
                axis_id=fid,
                question=f"Regarding {defs[fid]['description']}, what is your situation or preference? Approximate answers are fine.",
                rho=r["rho"],
                clear_gain=r["delta"],
                expected_gain=gains[fid],
                research_score=schedule["priorities"].get(fid, 0.0),
                prior_dispersion=raw["prior_dispersion"],
                remaining_if_clear=None,
                local_remaining={
                    d: max(0.0, priors[d] - gain) for d, gain in r["delta_by_decision"].items()
                },
                remaining_semantics=f"Per-decision expected conditional {dispersion_name}",
                cost=threshold,
                net_gain=gains[fid] - threshold,
                selected=fid in ids,
                research_selected=fid in schedule["priorities"],
                important=r["important"],
                eligible_before_cap=gains[fid] > threshold,
                cap=cap,
                omitted_by_cap=gains[fid] > threshold and fid not in ids,
                per_decision_delta=r["delta_by_decision"],
                delta_by_kind=r.get("delta_by_kind", {}),
                status=r["status"],
                cooldown_blocked=r.get("cooldown_blocked", False),
            )
        )
    question = (
        "\n".join(
            f"{i + 1}. " + next(r["question"] for r in rows if r["axis_id"] == fid)
            for i, fid in enumerate(ids)
        )
        if ids
        else None
    )
    samples = []
    out = dict(
        action=schedule["action"],
        schedule=schedule,
        question=question,
        selected_axis_ids=ids,
        question_scores=rows,
        batch_gate_margin=max((r["net_gain"] for r in rows if r["selected"]), default=0.0),
        prior_dispersion=raw["prior_dispersion"],
        answers={},
        current_conditions=[dict(id=f["id"], display_name=f["description"]) for f in factors],
        factor_status=deepcopy(model.factor_status),
        catalog=[],
        views={},
        score_cache_hit=False,
        rule_table_cache_hit=cached,
        rule_table=raw["normalized_rules"],
        rule_voi=raw,
        threshold=threshold,
        conditional_assumptions=conditional_assumptions(factors),
        metric=metric,
        rho_min=rho_min,
        selection_rule=f"Joint weighted EVPI over singles and effective pairs (Top{cap}), weighted research proxy",
        voi_method="local integration",
    )
    result = (samples, {"method": "decision_rules", "graphs": {}, "personas": {}}, out)
    return result

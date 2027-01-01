"""Task-derived factor definitions frozen before joint-state generation."""

from copy import deepcopy
import json
import re

from ..belief.particle import ParticleBelief
from ..utils.json import extract_json
from ..utils.trace import action_scope
from .factor_status import validate_status

DEPENDENCIES = """Model the uncertain USER characteristics that would make different
research reports or recommendations suitable for this person. Start from what the
user wants to accomplish and what would make an outcome good for them, then identify
relevant constraints, resources and operating context. Do not reduce personalization
to checking technical eligibility. People with identical circumstances can value
outcomes and tradeoffs differently, even when the feasible options stay the same.

Keep user goals and circumstances distinct from solutions the researcher should
recommend. If a technical arrangement is undecided, seek the underlying needs and
tradeoffs instead of merely treating every candidate arrangement as a personal trait.
An arrangement explicitly required by the user remains a genuine constraint. Do not
infer actual tastes, expertise or resources from occupation; represent possibilities
and askable uncertainties, not a biography. External facts belong to research.

Define each independently varying consequential factor with one clear meaning and
named possible values. Include all important factual prerequisites as well as goals;
there is no factor-count limit or preference quota, and no fixed taste checklist.
Check whether two people with your same generated values could still need materially
different advice because an important user condition was omitted. Do not manufacture
differences just to create questions. Known inputs hold across all hypothetical states.

Return JSON {conditions:[{id,description,values:[nonempty named strings],display_name,
elicitation_question,dependencies:[{deliverable_id,user_condition,consequence}]}],
independent_deliverables:[{deliverable_id,reason}]}.
Use a supplied task_spans ID for deliverable_id; the PROGRAM binds it to the exact
original query text. Do not copy, abbreviate or invent query quotes. A dependency
explains why a USER condition changes useful evidence, option ranking, emphasis or
implementation for that task part, not merely whether a law applies. It need not be
an already stated personal fact. Explain genuinely user-independent deliverables.

description begins [preference], [resource], [constraint] or [context]. display_name
is a precise plain-language topic usable in 'Regarding TOPIC, what is your situation
or requirement?'; no jargon, internal IDs or requests to choose a research strategy.
Ask for circumstances and priorities the user can describe, not a professional
classification they need the researcher to infer. Do not require the user to know
which legal/technical scheme fits before the research explains its consequences.
Every values entry is a JSON STRING, never a name/description object.
The elicitation_question, description and EVERY values entry must ask/answer the same
condition. Keep amounts/capacity distinct from their sources/routes, and current facts
distinct from future choices. Preserve explicit targets and their units. Fixed known
conditions may have one value; unknown conditions need meaningful alternatives, not
only an 'unknown' placeholder. Merge duplicates without merging distinct meanings.
These finite alternatives approximate uncertainty, not demographic probabilities.
"""

REVIEW = """Review the proposed user-condition inventory against the ORIGINAL task.
This is before sampling or search. Do not merely check that existing IDs have coverage.
Find omitted user conditions that could invalidate evidence/options/comparisons, and
check descriptions, elicitation questions and named values mean the same thing.
Split independently varying conditions if their different values change different
actions. Do not fold a target's measurement basis, target flexibility and holding
period into correlated profiles; do not conflate a country/jurisdiction with account
type, or an actual currency denomination with whether there are multiple currencies.
Do not include a factual detail only to complete a generic checklist; justify it from
the original requested output. A hypothetical contrast is not an observed user fact.
Include explicit known inputs where consequential and prevent hypotheses contradicting
them. Do not use language or occupation to infer location. Open values remain valid.
No factor-count cap and no ranking of what to ask now. No private persona or answer history.
Return JSON {upsert:[FULL corrected/new condition objects in the original schema],
remove_ids:[existing IDs replaced by different conditions or truly irrelevant],
explanation:string}. Preserve all unmentioned definitions. Each upsert needs id,
description,values,elicitation_question,dependencies with verbatim original query quotes.
Every description starts with EXACTLY ONE of [preference], [resource], [constraint],
[context]. Do not use combined tags or [known]; knownness belongs to factor_status.
Preserve explicitly specified numerical targets, measurement bases and product
preferences. Do not create uncertainty over alternatives the original user ruled out.
Use stable IDs for repaired meanings. Remove duplicate/conflated axes when splitting
them. Empty edits are valid if complete/consistent; don't invent changes to fill slots.
"""

STATES = """Generate a finite distribution over hypothetical USER states using the
FROZEN condition definitions. Do not rename, redefine, omit or add conditions here.
Every particle.preferences maps every condition ID to EXACTLY one string in its values.
No substitution of related conditions. Do not invent actual user observations. Preserve
known query/context constraints in all states. Unknown to us does not mean all samples
share 'unknown': represent different material possibilities across positive-weight states.
Do not create gratuitous correlations between unrelated factors. Support is approximate.
Return JSON {particles:[{id,preferences:{condition_id:allowed_value},weight}],
rhos:{condition_id:number},factor_status:{condition_id:{state,reason,evidence_quote}}}.
At most the supplied particle_count joint states; nonnegative weights sum to1. No factor
count cap. Return every condition in rhos and status. rho is current ability to answer,
not how certain we are. Judge what information is needed to answer: direct recall of
one's own current circumstances, understanding a tradeoff, or checking external records.
Unknown actual value is NOT evidence of inability to answer. Estimate readiness from
the elicitation question and available user statements; do not mechanically give all
unknowns .5, all factual factors high rho, or all preferences low rho. Use .5 when the
ability itself has no adequate basis. Do not infer actual location/wealth/knowledge
from occupation. Known facts do not automatically imply1. Explain each rho briefly in
rho_reasons:{condition_id:string}, separating an informed prior from observed ability.
state is askable/confirmed/deferred/irrelevant.
confirmed means the actual condition is resolved, never merely "not decided".
A reply expressing indecision leaves the condition unresolved.
Deferred means external facts must be checked, but does not remove VOI eligibility.
confirmed/deferred require a VERBATIM
quote from actual query/context, never generated definitions or hypotheses. Only mark
deferred if actual user says external checking is needed. Other than rho_reasons, no
extra top-level fields.
"""


def task_spans(query):
    """Literal task spans for reference binding; never model-generated quotations."""
    parts = [s.strip() for s in re.split(r"(?<=[。！？])|(?<=[.!?])\s+", query) if s.strip()]
    return [{"id": f"task-{i + 1}", "text": s} for i, s in enumerate(parts)]


def bind_task_references(raw, spans):
    """Convert known IDs only, preserving legacy exact-quote inventories."""
    result = deepcopy(raw)
    lookup = {s["id"]: s["text"] for s in spans}
    dependencies = [d for c in result.get("conditions", []) for d in c.get("dependencies", [])]
    dependencies += result.get("independent_deliverables", [])
    for dep in dependencies:
        if "deliverable_id" not in dep:
            continue
        key = dep.pop("deliverable_id")
        if not isinstance(key, str) or key not in lookup:
            raise ValueError("unknown original task span reference")
        if "deliverable_quote" in dep and dep["deliverable_quote"] != lookup[key]:
            raise ValueError("conflicting original task reference and quotation")
        dep["deliverable_quote"] = lookup[key]
    return result


def validate_contracts(raw, query):
    rows = raw.get("conditions")
    if not isinstance(rows, list) or not isinstance(raw.get("independent_deliverables"), list):
        raise ValueError("expected conditions and independent_deliverables")
    seen = set()
    for row in rows:
        fields = ("id", "description", "elicitation_question")
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError("condition needs definition and an elicitation question")
        if row["id"] in seen or not row["description"].startswith(
            ("[preference]", "[resource]", "[constraint]", "[context]")
        ):
            raise ValueError("duplicate condition or invalid kind")
        if "display_name" in row and (
            not isinstance(row["display_name"], str) or not row["display_name"].strip()
        ):
            raise ValueError("display name must be nonempty text")
        seen.add(row["id"])
        values = row.get("values")
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(v, str) or not v.strip() for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("condition needs distinct named values")
        deps = row.get("dependencies")
        if not isinstance(deps, list) or not deps:
            raise ValueError("condition needs a task-dependent consequence")
        for dep in deps:
            if any(
                not isinstance(dep.get(k), str) or not dep[k].strip()
                for k in ("deliverable_quote", "user_condition", "consequence")
            ):
                raise ValueError("dependency needs deliverable, condition and consequence")
            if dep["deliverable_quote"] not in query:
                raise ValueError("dependency must quote original query")
    for dep in raw["independent_deliverables"]:
        if (
            not dep.get("deliverable_quote")
            or dep["deliverable_quote"] not in query
            or not dep.get("reason")
        ):
            raise ValueError("independent deliverable needs query quote and reason")
    if not rows and not raw["independent_deliverables"]:
        raise ValueError("empty dependency inventory")
    return rows


def apply_contract_review(inventory, review):
    if not isinstance(review.get("explanation"), str) or not review["explanation"].strip():
        raise ValueError("contract review needs explanation")
    rows = {c["id"]: deepcopy(c) for c in inventory["conditions"]}
    removed = review.get("remove_ids")
    edits = review.get("upsert")
    if (
        not isinstance(removed, list)
        or len(set(removed)) != len(removed)
        or not set(removed) <= rows.keys()
        or not isinstance(edits, list)
    ):
        raise ValueError("invalid review edits")
    seen = set()
    for c in edits:
        if c.get("id") in seen or c.get("id") in removed:
            raise ValueError("duplicate/conflicting condition edits")
        seen.add(c.get("id"))
    for key in removed:
        del rows[key]
    for c in edits:
        rows[c["id"]] = deepcopy(c)
    return {**deepcopy(inventory), "conditions": list(rows.values())}


def canonicalize_contract_kinds(model, inventory):
    """Repair only invalid kind tags, preserving definitions/domains verbatim."""
    kinds = ("preference", "resource", "constraint", "context")
    invalid = [
        c
        for c in inventory["conditions"]
        if isinstance(c.get("description"), str)
        and not c["description"].startswith(tuple("[" + k + "]" for k in kinds))
    ]
    if not invalid:
        return inventory, None
    with action_scope(
        getattr(model, "observer", None),
        "user.factor_kind_repair",
        prompt_version="factor-contracts.kind-repair.v1",
    ):
        raw = extract_json(
            model.run(
                "Assign exactly one factor kind to each supplied condition. "
                'Return JSON {kinds:{id:"preference|resource|constraint|context"}}; do not rewrite definitions '
                "or domain values. Knownness is separate from kind.\n"
                + json.dumps(invalid, ensure_ascii=False)
            )
        )
    mapping = raw.get("kinds")
    if (
        not isinstance(mapping, dict)
        or set(mapping) != {c["id"] for c in invalid}
        or any(k not in kinds for k in mapping.values())
    ):
        raise ValueError("invalid condition kind repair")
    result = deepcopy(inventory)
    for c in result["conditions"]:
        if c["id"] in mapping:
            body = c["description"]
            if body.startswith("[") and "]" in body:
                body = body.split("]", 1)[1].lstrip()
            c["description"] = "[" + mapping[c["id"]] + "] " + body
    return result, raw


def assemble_initial_state(contracts, raw, query, context, particle_count):
    if set(raw) not in (
        {"particles", "rhos", "factor_status"},
        {"particles", "rhos", "factor_status", "rho_reasons"},
    ):
        raise ValueError("state generator cannot redefine factor fields")
    ids = {c["id"] for c in contracts}
    if not isinstance(raw["rhos"], dict) or set(raw["rhos"]) != ids:
        raise ValueError("rho must cover frozen conditions")
    if "rho_reasons" in raw and (
        not isinstance(raw["rho_reasons"], dict)
        or set(raw["rho_reasons"]) != ids
        or any(not isinstance(v, str) or not v.strip() for v in raw["rho_reasons"].values())
    ):
        raise ValueError("rho reasons must cover frozen conditions")
    # Historical low/high fields are contrast labels, not an ordering. Derive them
    # from the frozen domain rather than asking a model to paraphrase them again.
    axes = [
        {k: c[k] for k in ("id", "description")}
        | {"low": c["values"][0], "high": c["values"][-1], "rho": raw["rhos"][c["id"]]}
        for c in contracts
    ]
    parameters = {"axes": axes, "particles": deepcopy(raw["particles"])}
    belief = ParticleBelief.from_dict(parameters)
    if not 1 <= len(belief.particles) <= particle_count:
        raise ValueError("factor support budget")
    for c in contracts:
        values = {p.preferences[c["id"]] for p in belief.particles}
        if not values <= set(c["values"]):
            raise ValueError("sample value changes frozen condition meaning: " + c["id"])
        active_values = {p.preferences[c["id"]] for p in belief.particles if p.weight > 0}
        if (
            raw["factor_status"].get(c["id"], {}).get("state") == "askable"
            and len(c["values"]) > 1
            and len(active_values) < 2
        ):
            raise ValueError("askable condition lost all contrasts in support: " + c["id"])
    validate_status(raw["factor_status"], axes, {"query": query, "context": context})
    return parameters


def initialize_with_contracts(model, query, context, particle_count=8, *, semantic_review=False):
    spans = task_spans(query)
    payload = {"query": query, "public_context": context, "task_spans": spans}
    with action_scope(
        getattr(model, "observer", None),
        "user.factor_dependencies",
        prompt_version="factor-contracts.dependencies.v3-user-conditions",
    ):
        inventory = bind_task_references(
            extract_json(model.run(DEPENDENCIES + "\n" + json.dumps(payload, ensure_ascii=False))),
            spans,
        )
    validate_contracts(inventory, query)
    review = None
    final_inventory = inventory
    if semantic_review:
        with action_scope(
            getattr(model, "observer", None),
            "user.factor_review",
            prompt_version="factor-contracts.review.v1",
        ):
            review = extract_json(
                model.run(
                    REVIEW
                    + "\n"
                    + json.dumps({**payload, "proposed_inventory": inventory}, ensure_ascii=False)
                )
            )
        final_inventory = apply_contract_review(inventory, review)
    final_inventory, kind_repair = canonicalize_contract_kinds(model, final_inventory)
    contracts = validate_contracts(final_inventory, query)
    state_payload = {
        "query": query,
        "public_context": context,
        "conditions": contracts,
        "particle_count": particle_count,
    }
    last_error = None
    for attempt in range(2):
        try:
            with action_scope(
                getattr(model, "observer", None),
                "user.initialize_factors",
                prompt_version="factor-contracts.states.v1",
            ):
                raw = extract_json(
                    model.run(STATES + "\n" + json.dumps(state_payload, ensure_ascii=False))
                )
            params = assemble_initial_state(contracts, raw, query, context, particle_count)
            break
        except (ValueError, TypeError, KeyError) as exc:
            if attempt:
                raise
            last_error = str(exc)
            state_payload = {**state_payload, "repair_error": last_error}
    coverage = [
        {
            "deliverable": d["deliverable_quote"],
            "dependency": d["user_condition"],
            "factor_ids": [c["id"]],
            "reason": d["consequence"],
        }
        for c in contracts
        for d in c["dependencies"]
    ]
    coverage.extend(
        {
            "deliverable": d["deliverable_quote"],
            "dependency": "No user-dependent condition",
            "factor_ids": [],
            "reason": d["reason"],
        }
        for d in final_inventory["independent_deliverables"]
    )
    return {
        "parameters": params,
        "factor_status": raw["factor_status"],
        "coverage": coverage,
        "contracts": final_inventory,
        "initial_contracts": inventory,
        "review": review,
        "kind_repair": kind_repair,
        "rho_reasons": raw.get("rho_reasons"),
        "state_repair_error": last_error,
    }

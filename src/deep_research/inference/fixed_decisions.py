"""Freeze graph-derived decision geometry before proposing question alternatives."""

import json
import hashlib
from copy import deepcopy
from .decision_views import score_views, validate_catalog, ROLES, position
from .factor_status import filter_deferred
from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..prompts.output_examples import DECISIONS_EXAMPLE

DECISIONS = (
    """Extract material research decisions from the supplied conditional graphs.
Do NOT generate questions or answer partitions. This output will be frozen before
question generation. Separate deciding what evidence/options/actions apply from
wording a question. Merge repeated consequences (e.g. several mentions of the same
liquidity decision); do not duplicate a decision to increase its weight. Preserve
different actionable consequences, including original task deliverables not yet
well researched. No factor-count quota or priority bonus for shared prerequisites.
Compact graphs may attach factor_ids directly to concepts instead of listing
prerequisites. Treat these as dependency links, not as an extra importance bonus.
Preserve their distinct research consequences or explain why they do not define a
material decision. EVERY factor_id attached to ANY concept must occur in a decision's
factor_ids or in excluded_factors with a reason. Common mention alone is not disagreement.
Use only supplied graphs/states/context, never private user information. Hypothetical
states are not observations. Every prerequisite axis must occur in a decision's
factor_ids or in excluded_factors with a substantive reason, not merely "lower priority".
Return JSON {decisions:[{id, description, factor_ids:[existing axis IDs],
options:[distinct concrete research/check/recommendation actions],
states:[{sample:integer, role:core|condition|explain|exclude|background,
option:zero-based index, concept_indices:[indices in that sample graph]}]}],
excluded_factors:[{axis_id,reason}]}. Cover each sample exactly once per decision.
One sample has ONE aggregate role and option, even if several concepts support it.
For two samples, states has exactly two records, e.g.
[{"sample":0,"role":"core","option":0,"concept_indices":[0,2]},
 {"sample":1,"role":"condition","option":1,"concept_indices":[1]}].
Never repeat sample 0 to give its second concept a different role.
"""
    + DECISIONS_EXAMPLE
    + """Each decision needs at least two action options; at least one referenced graph concept
per state. sample and concept_indices are ZERO-BASED positions in the supplied lists.
Check each reference against that particular sample's concept count.
Merge semantic duplicates; do not substitute "ask user" for consequences.
Different labels must represent genuinely different actions, not paraphrases.
"""
)

QUESTIONS = """Propose up to THREE differently scoped natural question alternatives
using the FROZEN research decisions. You cannot alter decisions or their state mapping.
Check coverage across consequential decisions before choosing alternatives; avoid
filling the pool with variants of one topic while omitting different applicability
conditions. Explain uncovered decisions in coverage, including why they cannot be
usefully combined now. No fixed mandatory factor, full checklist or coverage bonus.
Combine shared prerequisites with other related factors when they jointly inform a
concrete decision. Allow Q1=ask(ABC), Q2=ask(ABCD), as coherent alternatives, not a
mandatory series. Use separately answerable clauses. Prefer a concrete circumstance,
rough range or constraint when it changes action; don't force small/medium/large
labels when they would not support a recommendation. Do not demand precise numbers.
Allow partial/uncertain answers; do not infer independently varying attributes from
one another or grant information not explicitly asked. Exclude confirmed/irrelevant factors. Unresolved factors compete using rho and VOI. Choose the genuine primary axis, not the axis with highest rho.
Return JSON {issues:[{topic, axis_id, axis_ids, question, answers:[at least 2 concise possible
whole-utterance answers], factor_clauses:{axis_id:verbatim question substring},
states:[{sample:integer, answer:zero-based index}]}],
coverage:[{decision_id, candidate_indices:[zero-based issue indices], reason}]}.
Each issue must map every hypothetical sample exactly once. Only modeled sample
values inform hypothetical answers, never hidden persona. There is NO four-answer
category limit: preserve distinct modeled replies, even for a single categorical
factor with many possible values. Unused hypothetical labels need not be enumerated.
These labels are an internal partition, not a menu shown to the user. Do not drop an
otherwise useful factor because it has many values. A compound question still needs
coherent scope and must preserve partial answers without inventing information. No
question is also valid.
The question text ALONE is shown to the user, not the hypothetical answer labels.
Explicitly ask every axis_ids factor in plain words with separate short clauses;
provide the exact asking clause for each in factor_clauses. Broad phrases like
"your setup", "which situation" or "implementation help" do not ask all underlying
attributes. An answer about desired help does not reveal experience; an account-type
answer does not reveal jurisdiction. Do not score those unrequested attributes.
Ask for the actual condition, never what the researcher should assume. Avoid forcing
a menu of correlated profiles; allow the user to answer clauses independently.
When shown_findings are supplied, use their concrete tradeoffs to make questions
answerable, rather than generic high/medium/low labels. For an evidence-assisted
question add evidence_basis:[{claim_id,quote,reason}] citing an exact substring of a
shown finding; preserve conditionality and units. Explain how seeing that consequence
helps the user answer now. Direct self-report questions may have evidence_basis:[];
do not invent a material-dependent question or claim that merely reading confirms a
preference. Without shown material, no evidence_basis citation is allowed.
"""


def canonical_decision_options(raw):
    """Merge byte-identical action strings and remap indices, never infer synonyms."""
    fixed = deepcopy(raw)
    aliases = {}
    for row in fixed.get("decisions", []):
        options = row.get("options")
        if not isinstance(options, list) or any(not isinstance(o, str) for o in options):
            continue  # Original validator still owns malformed types.
        unique = list(dict.fromkeys(options))
        if len(unique) == len(options):
            continue
        mapping = {i: unique.index(option) for i, option in enumerate(options)}
        for state in row.get("states", []):
            index = state.get("option")
            if type(index) is int and index in mapping:
                state["option"] = mapping[index]
        row["options"] = unique
        aliases[row.get("id", "")] = mapping
    return fixed, aliases


def decision_matrix(raw, bundle, samples, axis_ids):
    rows = raw.get("decisions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected nonempty decision space")
    seen, covered = set(), set()
    signatures = {s.id: [] for s in samples}
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("decision IDs must be unique")
        seen.add(row["id"])
        factors = row.get("factor_ids")
        if not isinstance(factors, list) or not set(factors) <= axis_ids:
            raise ValueError("unknown decision factors")
        covered.update(factors)
        options = row.get("options")
        if (
            not isinstance(row.get("description"), str)
            or not row["description"].strip()
            or not isinstance(options, list)
            or not options
            or any(not isinstance(o, str) or not o.strip() for o in options)
            or len(set(options)) != len(options)
        ):
            raise ValueError("invalid decision description/options")
        states = row.get("states", [])
        if len(states) != len(samples) or {r.get("sample") for r in states} != set(
            range(len(samples))
        ):
            raise ValueError("decision must cover each sample exactly once")
        labels = {}
        for state in states:
            i = state["sample"]
            if (
                type(i) is not int
                or state.get("role") not in ROLES
                or not position(state.get("option"), len(options))
            ):
                raise ValueError("invalid decision state")
            refs = state.get("concept_indices")
            # An excluded/background consequence may be absent from this view.
            # References are provenance only: distance uses role/option below.
            # Do not invent a reference or reinterpret a substantive action.
            if (
                not isinstance(refs, list)
                or (not refs and state["role"] not in {"exclude", "background"})
                or any(
                    not position(k, len(bundle["graphs"][samples[i].id]["concepts"])) for k in refs
                )
            ):
                raise ValueError("decision needs existing graph references")
            labels[samples[i].id] = [state["role"], state["option"]]
        if not factors:
            if len({tuple(label) for label in labels.values()}) != 1:
                raise ValueError("varying decision needs a user-factor dependency")
            # Common writing/citation tasks do not contribute to user-state distance.
            continue
        for sid, label in labels.items():
            signatures[sid].extend(label)
    excluded = raw.get("excluded_factors", [])
    if not isinstance(excluded, list):
        raise ValueError("invalid exclusions")
    for item in excluded:
        if (
            item.get("axis_id") not in axis_ids
            or not isinstance(item.get("reason"), str)
            or not item["reason"].strip()
        ):
            raise ValueError("excluded factor needs a reason")
    required = {p["axis_id"] for g in bundle["graphs"].values() for p in g.get("prerequisites", [])}
    required.update(
        f
        for g in bundle["graphs"].values()
        for c in g.get("concepts", [])
        for f in c.get("factor_ids", [])
    )
    missing = required - covered - {x["axis_id"] for x in excluded}
    if missing:
        raise ValueError(
            "prerequisite silently lost from decision inventory: " + ", ".join(sorted(missing))
        )
    return {
        i: {
            j: (sum(a != b for a, b in zip(si, sj)) / len(si) if si else 0.0)
            for j, sj in signatures.items()
        }
        for i, si in signatures.items()
    }


def compare_fixed_decisions(
    model,
    bundle,
    belief,
    samples,
    *,
    query="",
    history=(),
    factor_status=None,
    cost=0.02,
    decision_space=None,
    answer_unit_cost=None,
    shown_findings=(),
    **kwargs,
):
    axes = belief.estimation_parameters()["axes"]
    payload = {
        "query": query,
        "history": list(history),
        "axes": axes,
        "shown_findings": list(shown_findings),
        "factor_status": factor_status,
        "states": [
            {
                "sample": i,
                "weight": s.weight,
                "factors": s.preferences,
                "graph": bundle["graphs"][s.id],
            }
            for i, s in enumerate(samples)
        ],
    }
    # Public context only; strip duplicate per-state rendered personas.
    if samples:
        person = json.loads(bundle["personas"][samples[0].id])
        payload["public_context"] = person.get("public_context", "")
    if decision_space is None:
        with action_scope(
            getattr(model, "observer", None),
            "plan_graph.decisions",
            prompt_version="fixed-decisions.v1",
        ):
            decision_space = extract_json(
                model.run(DECISIONS + "\n" + json.dumps(payload, ensure_ascii=False))
            )
    # An extractor may list report-production stages with differing option labels.
    # With no declared user dependency these are not user-clarifiable decisions.
    # Preserve them in the audit instead of counting arbitrary writing-stage labels.
    raw_decision_space = decision_space
    non_user = [d for d in decision_space.get("decisions", []) if d.get("factor_ids") == []]
    if non_user:
        decision_space = {
            **decision_space,
            "decisions": [d for d in decision_space["decisions"] if d.get("factor_ids") != []],
        }
    matrix = decision_matrix(decision_space, bundle, samples, {a["id"] for a in axes})
    frozen = json.dumps(decision_space, ensure_ascii=False, sort_keys=True)
    question_payload = {k: v for k, v in payload.items() if k != "states"}
    question_payload["states"] = [
        {k: v for k, v in row.items() if k != "graph"} for row in payload["states"]
    ]
    question_payload["frozen_decisions"] = decision_space
    instruction = QUESTIONS
    if answer_unit_cost is not None:
        from .answer_units import INSTRUCTION

        instruction += "\n" + INSTRUCTION
        question_payload["question_cost_model"] = {
            "one_unit_cost": cost,
            "extra_unit_cost": answer_unit_cost,
        }
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.compare",
        prompt_version="fixed-decisions.questions.v1",
    ):
        raw = extract_json(
            model.run(instruction + "\n" + json.dumps(question_payload, ensure_ascii=False))
        )
    filtered, excluded = filter_deferred(raw, factor_status)
    rows = filtered.get("issues")
    if not isinstance(rows, list) or len(rows) > 3:
        raise ValueError("expected up to three candidate issues")
    issues, counts, costs = [], [], []
    views = {
        s.id: {"concepts": bundle["graphs"][s.id]["concepts"], "treatments": []} for s in samples
    }
    for k, row in enumerate(rows):
        issue = {f: row[f] for f in ("topic", "axis_id", "axis_ids", "question", "answers")}
        clauses = row.get("factor_clauses")
        if (
            not isinstance(clauses, dict)
            or set(clauses) != set(issue["axis_ids"])
            or any(
                not isinstance(c, str) or not c.strip() or c not in issue["question"]
                for c in clauses.values()
            )
        ):
            raise ValueError("every requested factor needs its explicit question clause")
        issue["axis_ids"] = [issue["axis_id"]] + [
            a for a in issue["axis_ids"] if a != issue["axis_id"]
        ]
        evidence = row.get("evidence_basis", [])
        sources = {c["id"]: c["statement"] for c in shown_findings}
        if not isinstance(evidence, list):
            raise ValueError("evidence basis must be a list")
        for ref in evidence:
            if (
                ref.get("claim_id") not in sources
                or not isinstance(ref.get("quote"), str)
                or not ref["quote"].strip()
                or ref["quote"] not in sources[ref["claim_id"]]
                or not isinstance(ref.get("reason"), str)
                or not ref["reason"].strip()
            ):
                raise ValueError("question must cite an actually shown finding")
        issue["evidence_basis"] = evidence
        if answer_unit_cost is not None:
            from .answer_units import answer_unit_count, unit_cost

            count = answer_unit_count(row)
            counts.append(count)
            costs.append(unit_cost(count, cost, answer_unit_cost))
            issue["answer_units"] = row["answer_units"]
        # Legacy display/selection adapter only. These fields NEVER define distance.
        issue["future_options"] = ["unresolved", "resolved"]
        issues.append(issue)
        records = row.get("states", [])
        if len(records) != len(samples) or {r.get("sample") for r in records} != set(
            range(len(samples))
        ):
            raise ValueError("candidate must cover each sample exactly once")
        for rec in records:
            if type(rec["sample"]) is not int:
                raise ValueError("invalid sample index")
            views[samples[rec["sample"]].id]["treatments"].append(
                {
                    "issue": k,
                    "answer": rec["answer"],
                    "role": "condition",
                    "future": 0,
                    "reason": "Answer partition only; fixed decision geometry",
                }
            )
    if issues:
        validate_catalog({"issues": issues}, {a["id"] for a in axes}, max_answers=None)
        result = score_views(
            views,
            {s.id: s.weight for s in samples},
            issues,
            {a["id"]: a["rho"] for a in axes},
            cost,
            max_concepts=None,
            distance_matrix=matrix,
            question_costs=costs if answer_unit_cost is not None else None,
        )
    else:
        result = {
            "action": "research",
            "prior_dispersion": None,
            "question_scores": [],
            "selected_issue": None,
        }
    result.update(
        catalog=issues,
        views=views,
        raw_comparison=raw,
        excluded_unaskable=excluded,
        raw_decision_space=raw_decision_space,
        excluded_non_user_decisions=non_user,
        decision_space=decision_space,
        decision_space_sha256=hashlib.sha256(frozen.encode()).hexdigest(),
        proxy="equal-weight role/action distance over frozen decisions, independent of candidate catalog",
    )
    if answer_unit_cost is not None:
        result["question_cost_model"] = {
            "one_unit_cost": cost,
            "extra_unit_cost": answer_unit_cost,
            "unit_counts": counts,
            "costs": costs,
            "unit_annotation": "model-generated clauses, structurally checked; semantic grouping not proven",
        }
    return result

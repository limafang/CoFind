"""Bounded metadata repair; never rewrite frozen decisions or their state labels."""

from copy import deepcopy
import json

from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..prompts.output_examples import example, DECISION


def invalid_decision_samples(raw, samples):
    """Find decisions without exactly one record for every supplied sample."""
    expected = set(range(len(samples)))
    return [
        d["id"]
        for d in raw["decisions"]
        if not isinstance(d.get("states"), list)
        or len(d["states"]) != len(samples)
        or any(not isinstance(s, dict) or type(s.get("sample")) is not int for s in d["states"])
        or {s["sample"] for s in d["states"]} != expected
    ]


def repair_decision_samples(model, raw, bundle, samples):
    """One explicit semantic repair, only for malformed per-sample records.

    Never resolve conflicting roles/options by dropping records or taking a vote.
    The caller must run the full geometry validator on the returned output.
    """
    decisions = raw["decisions"]
    if len({d["id"] for d in decisions}) != len(decisions):
        raise ValueError("Cannot repair duplicate decision IDs")
    affected = invalid_decision_samples(raw, samples)
    if not affected:
        raise ValueError("No malformed sample records to repair")
    editable = {}
    preserved = {}
    for decision in decisions:
        if decision["id"] not in affected:
            continue
        records = decision.get("states", [])
        if not isinstance(records, list) or any(
            not isinstance(s, dict)
            or type(s.get("sample")) is not int
            or not 0 <= s["sample"] < len(samples)
            for s in records
        ):
            raise ValueError("Cannot infer unknown sample identities")
        grouped = {i: [s for s in records if s["sample"] == i] for i in range(len(samples))}
        editable[decision["id"]] = [i for i, rows in grouped.items() if len(rows) != 1]
        preserved[decision["id"]] = {
            i: deepcopy(rows[0]) for i, rows in grouped.items() if len(rows) == 1
        }
    payload = dict(
        decisions=[d for d in decisions if d["id"] in affected],
        editable_samples=editable,
        samples=[
            dict(sample=i, graph=bundle["graphs"][s.id], factors=s.preferences)
            for i, s in enumerate(samples)
        ],
    )
    instruction = """Correct malformed per-sample decision records using ONLY the supplied
conditional graphs and hypothetical factors. Do not generate questions or optimize
question scores. Decision IDs, descriptions, factor dependencies and action options
are FROZEN. Change only editable_samples; existing single-record samples are frozen
and must be copied unchanged. For each listed decision choose exactly ONE aggregate role and ONE option
per sample; combine its supporting concept indices into that single record. Do not
emit a second record to describe another role or concept for the same sample.
Return only {"states_by_decision":{"existing decision ID":[{"sample":0,
"role":"core|condition|explain|exclude|background","option":0,
"concept_indices":[0]}]}}. Each list must cover all supplied sample indices exactly
once. All references must exist in that sample's graph. Change no other decision.
""" + example(
        {"states_by_decision": {"d1": DECISION["states"]}},
        "Toy input: only decision d1 has malformed records; there are exactly TWO samples. "
        "Concept0 exists in each graph. Choose labels from those graphs, not the example.",
    )
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.decisions",
        prompt_version="factor-batch.decisions.sample-repair.v2",
    ):
        patch = extract_json(
            model.run(instruction + "\n" + json.dumps(payload, ensure_ascii=False))
        )
    if not isinstance(patch, dict) or set(patch) != {"states_by_decision"}:
        raise ValueError("Sample repair may only replace listed decision states")
    replacements = patch["states_by_decision"]
    if not isinstance(replacements, dict) or set(replacements) != set(affected):
        raise ValueError("Sample repair must cover exactly the malformed decisions")
    fixed = deepcopy(raw)
    for decision in fixed["decisions"]:
        if decision["id"] in replacements:
            rows = replacements[decision["id"]]
            if (
                not isinstance(rows, list)
                or any(not isinstance(s, dict) or type(s.get("sample")) is not int for s in rows)
                or len(rows) != len({s["sample"] for s in rows})
                or not set(editable[decision["id"]])
                <= {s["sample"] for s in rows}
                <= set(range(len(samples)))
            ):
                raise ValueError("Sample repair still has missing or duplicate sample records")
            supplied = {s["sample"]: s for s in rows}
            # Never use LLM changes to already valid single-record samples.
            decision["states"] = [
                deepcopy(
                    preserved[decision["id"]][i] if i in preserved[decision["id"]] else supplied[i]
                )
                for i in range(len(samples))
            ]
    if invalid_decision_samples(fixed, samples):
        raise ValueError("Sample repair still has missing or duplicate sample records")
    return fixed


def repair_decision_metadata(model, raw, bundle, samples, axes):
    decisions = raw["decisions"]
    by_id = {d["id"]: d for d in decisions}
    if len(by_id) != len(decisions):
        raise ValueError("Cannot metadata-repair duplicate decision IDs")
    for decision in decisions:
        indices = [state["sample"] for state in decision["states"]]
        if len(indices) != len(samples) or set(indices) != set(range(len(samples))):
            raise ValueError(
                "Cannot metadata-repair missing or conflicting per-sample action labels"
            )
    occurrences = {}
    for i, sample in enumerate(samples):
        graph = bundle["graphs"][sample.id]
        for j, concept in enumerate(graph["concepts"]):
            for axis in concept.get("factor_ids", []):
                occurrences.setdefault(axis, []).append(
                    dict(sample=i, concept=j, title=concept["title"])
                )
        for item in graph.get("prerequisites", []):
            occurrences.setdefault(item["axis_id"], []).append(
                dict(sample=i, reason=item.get("reason", ""))
            )
    covered = {f for d in decisions for f in d["factor_ids"]}
    covered.update(e["axis_id"] for e in raw.get("excluded_factors", []))
    missing = set(occurrences) - covered
    invalid = {}
    for decision in decisions:
        for state in decision["states"]:
            i = state["sample"]
            if type(i) is not int or not 0 <= i < len(samples):
                raise ValueError("Cannot metadata-repair unknown samples")
            concepts = bundle["graphs"][samples[i].id]["concepts"]
            refs = state.get("concept_indices")
            if (
                not isinstance(refs, list)
                or (not refs and state["role"] not in {"exclude", "background"})
                or any(type(j) is not int or not 0 <= j < len(concepts) for j in refs)
            ):
                invalid[(decision["id"], i)] = dict(
                    decision_id=decision["id"],
                    sample=i,
                    role=state["role"],
                    option=state["option"],
                    invalid_indices=refs,
                    concepts=[dict(index=j, title=c["title"]) for j, c in enumerate(concepts)],
                )
    if not missing and not invalid:
        raise ValueError("No missing dependency or invalid reference to metadata-repair")
    definitions = {a["id"]: a["description"] for a in axes}
    payload = dict(
        decisions=[
            {k: d[k] for k in ("id", "description", "factor_ids", "options")} for d in decisions
        ],
        missing_dependencies=[
            dict(axis_id=f, description=definitions[f], occurrences=occurrences[f])
            for f in sorted(missing)
        ],
        invalid_references=list(invalid.values()),
    )
    instruction = """Repair ONLY the listed missing dependency links and invalid graph references.
The decisions, options and per-sample roles/options are FROZEN; do not rewrite them.
Return JSON {"dependencies":[{"axis_id":"listed missing ID","decision_ids":["existing decision ID"],
"reason":"brief semantic connection"}],"references":[{"decision_id":"existing ID","sample":0,
"concept_indices":[0]}]}.
Cover EVERY listed missing axis exactly once. Link it to existing decisions supported
by the concept consequences; use decision_ids=[] plus a reason when no material
decision applies. Cover EVERY listed invalid reference exactly once with valid
zero-based concept indices for that same sample. Do not edit any unlisted item,
create a decision, change a state label or try to achieve a question score.
Empty lists are valid only when that repair category has no listed items.
""" + example(
        {
            "dependencies": [
                {
                    "axis_id": "f01",
                    "decision_ids": ["d1"],
                    "reason": "Permission to upload changes the backup route",
                }
            ],
            "references": [{"decision_id": "d1", "sample": 0, "concept_indices": [0]}],
        },
        "Toy input lists missing dependency f01 and invalid reference (d1,sample0); "
        "d1 already exists and sample0 has concept0. Actual empty repair categories require [].",
    )
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.decisions",
        prompt_version="factor-batch.decisions.metadata-repair.v1",
    ):
        patch = extract_json(
            model.run(instruction + "\n" + json.dumps(payload, ensure_ascii=False))
        )
    if set(patch) != {"dependencies", "references"}:
        raise ValueError("Metadata repair needs dependencies and references only")
    deps = patch["dependencies"]
    refs = patch["references"]
    if (
        not isinstance(deps, list)
        or len(deps) != len(missing)
        or {d.get("axis_id") for d in deps} != missing
    ):
        raise ValueError("Metadata repair must cover exactly the missing dependencies")
    if (
        not isinstance(refs, list)
        or len(refs) != len(invalid)
        or {(r.get("decision_id"), r.get("sample")) for r in refs} != set(invalid)
    ):
        raise ValueError("Metadata repair must cover exactly the invalid references")
    fixed = deepcopy(raw)
    targets = {d["id"]: d for d in fixed["decisions"]}
    for dependency in deps:
        ids = dependency["decision_ids"]
        reason = dependency["reason"]
        if (
            set(dependency) != {"axis_id", "decision_ids", "reason"}
            or not isinstance(ids, list)
            or len(set(ids)) != len(ids)
            or not set(ids) <= set(targets)
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("Invalid dependency metadata repair")
        axis = dependency["axis_id"]
        if not ids:
            fixed.setdefault("excluded_factors", []).append(dict(axis_id=axis, reason=reason))
        for decision_id in ids:
            if axis not in targets[decision_id]["factor_ids"]:
                targets[decision_id]["factor_ids"].append(axis)
    for ref in refs:
        if set(ref) != {"decision_id", "sample", "concept_indices"}:
            raise ValueError("Reference repair may only replace concept_indices")
        state = next(
            s for s in targets[ref["decision_id"]]["states"] if s["sample"] == ref["sample"]
        )
        state["concept_indices"] = deepcopy(ref["concept_indices"])
    return fixed

"""Shadow-only semantic observation of both sides of the coupled EM loop.

No thresholds are fitted to a historical run. This module does not replace the existing
stopping rule. A stable transition may still be stalled or unassessable. Live and replay
use the same snapshots, validator and consecutive-round accounting.
"""

from copy import deepcopy

from ..prompts.convergence import PROMPT_VERSION, render_convergence_prompt
from ..utils.json import extract_json
from ..utils.trace import action_scope


def capture(round_no, graph, belief, assessment, *, valid=True):
    """Capture public algorithm state, never simulator-private state or future artifacts."""
    question = assessment.get("question") if assessment else None
    state = {k: v for k, v in belief.items() if k != "observations"}
    state["answers"] = [o for o in belief.get("observations", []) if o.get("kind") == "answer"]
    state["exposures"] = [o for o in belief.get("observations", []) if o.get("kind") == "exposure"]
    return deepcopy(
        {
            "round": round_no,
            "valid": valid,
            "graph": graph,
            "belief": state,
            "assessment": {
                "question": question,
                "action": (assessment or {}).get("action"),
                "ask_value": (assessment or {}).get("ask_value"),
            },
        }
    )


def graph_delta(before, after):
    old = {c["id"]: c for c in before.get("concepts", [])}
    new = {c["id"]: c for c in after.get("concepts", [])}
    old_links = {
        (x["claim_id"], x["concept_id"], x.get("role")) for x in before.get("claim_links", [])
    }
    new_links = {
        (x["claim_id"], x["concept_id"], x.get("role")) for x in after.get("claim_links", [])
    }
    return {
        "nodes_added": sorted(new.keys() - old.keys()),
        "nodes_removed": sorted(old.keys() - new.keys()),
        "reparented": sorted(
            k for k in old.keys() & new.keys() if old[k]["parent_id"] != new[k]["parent_id"]
        ),
        "retitled": sorted(
            k for k in old.keys() & new.keys() if old[k]["title"] != new[k]["title"]
        ),
        "links_added": len(new_links - old_links),
        "links_removed": len(old_links - new_links),
    }


def transition_payload(previous, current, query, context):
    """Compact stable refs; preserve updates to old evidence and old claims, not only new IDs."""
    old = previous["graph"]["corpus"]
    new = current["graph"]["corpus"]
    maps = {}
    for name, prefix in [("claims", "c"), ("evidence", "e")]:
        ids = list(dict.fromkeys([x["id"] for x in old[name]] + [x["id"] for x in new[name]]))
        maps[name] = {cid: f"{prefix}{i}" for i, cid in enumerate(ids, 1)}
    delta = {}
    for name in ("claims", "evidence"):
        old_items = {x["id"]: x for x in old[name]}
        new_items = {x["id"]: x for x in new[name]}
        delta[name] = [
            maps[name][cid]
            for cid in old_items.keys() | new_items.keys()
            if old_items.get(cid) != new_items.get(cid)
        ]
        delta[name].sort()

    nodes = list(
        dict.fromkeys(
            c["id"] for snap in (previous, current) for c in snap["graph"]["projection"]["concepts"]
        )
    )
    node_map = {cid: f"n{i}" for i, cid in enumerate(nodes, 1)}

    def view(snap):
        p = snap["graph"]["projection"]
        return {
            "concepts": [
                {
                    "id": node_map[c["id"]],
                    "title": c["title"],
                    "parent": node_map.get(c["parent_id"]),
                }
                for c in p["concepts"]
            ],
            "links": [
                [maps["claims"][l["claim_id"]], node_map[l["concept_id"]], l.get("role")]
                for l in p["claim_links"]
            ],
            "pending": [maps["claims"][cid] for cid in p.get("pending", [])],
        }

    def user(snap):
        b = deepcopy(snap["belief"])
        # Attach moments to semantic IDs rather than asking a model to align two arrays.
        mean, covariance = b.pop("mean", None), b.pop("covariance", None)
        if mean is not None and covariance is not None:
            for i, axis in enumerate(b["axes"]):
                axis["mean"] = mean[i]
                axis["variance"] = covariance[i][i]
                axis["covariance"] = {
                    other["id"]: covariance[i][j] for j, other in enumerate(b["axes"])
                }
        for i, answer in enumerate(b["answers"], 1):
            answer["ref"] = f"a{i}"
        for exposure in b["exposures"]:
            exposure["claim_ids"] = [
                maps["claims"].get(cid, "unavailable") for cid in exposure.get("claim_ids", [])
            ]
        # Sample IDs need not denote the same coordinates across rounds. Never match them
        # to assert a stable answer partition; question meaning and full beliefs are supplied.
        q = (snap["assessment"] or {}).get("question")
        b["question"] = {k: v for k, v in (q or {}).items() if k != "answers"} or None
        b["action"] = snap["assessment"].get("action")
        return b

    claims = []
    for snap_name, corpus in [("before", old), ("after", new)]:
        claims.append(
            (
                snap_name,
                [
                    {
                        "id": maps["claims"][c["id"]],
                        "statement": c["statement"],
                        "evidence": [
                            [maps["evidence"][e["evidence_id"]], e["relation"]]
                            for e in c.get("evidence", [])
                        ],
                    }
                    for c in corpus["claims"]
                ],
            )
        )
    changed_evidence = set(delta["evidence"])
    # Full text of updated/new evidence on BOTH sides catches contradictions on old claims.
    evidence = {
        side: [
            {"id": maps["evidence"][e["id"]], "content": e["content"]}
            for e in corpus["evidence"]
            if maps["evidence"][e["id"]] in changed_evidence
        ]
        for side, corpus in [("before", old), ("after", new)]
    }
    payload = {
        "query": query,
        "public_context": context,
        "round": current["round"],
        "previous_round": previous["round"],
        "material_delta": delta,
        "claims": dict(claims),
        "changed_evidence": evidence,
        "world_views": {"before": view(previous), "after": view(current)},
        "user_estimates": {"before": user(previous), "after": user(current)},
    }
    return payload, maps


def validate(value, payload):
    if not isinstance(value, dict) or set(value) != {
        "world",
        "user",
        "blocking_gaps",
        "coverage_unknown",
    }:
        raise ValueError("audit requires world, user, blocking_gaps, coverage_unknown")
    if type(value["coverage_unknown"]) is not bool or not isinstance(value["blocking_gaps"], list):
        raise ValueError("invalid coverage assessment")
    allowed = {
        "claims": {c["id"] for group in payload["claims"].values() for c in group},
        "evidence": {
            ref for group in payload["claims"].values() for c in group for ref, _ in c["evidence"]
        },
        "axes": {a["id"] for b in payload["user_estimates"].values() for a in b["axes"]},
        "answers": {a["ref"] for b in payload["user_estimates"].values() for a in b["answers"]},
    }
    for side in ("world", "user"):
        result = value[side]
        if not isinstance(result, dict) or set(result) != {"status", "reason", "effects"}:
            raise ValueError("invalid side result")
        if result["status"] not in ("stable", "changed", "unknown") or not _text(result["reason"]):
            raise ValueError("invalid side status or rationale")
        effects = result["effects"]
        if not isinstance(effects, list) or bool(effects) != (result["status"] == "changed"):
            raise ValueError("only changed sides require effects")
        for effect in effects:
            if not isinstance(effect, dict) or set(effect) != {
                "before",
                "after",
                "consequence",
                "parameter_changes",
                *allowed,
            }:
                raise ValueError("invalid effect schema")
            if not all(_text(effect[k]) for k in ("before", "after", "consequence")):
                raise ValueError("effect needs concrete before/after/consequence")
            if effect["before"].strip() == effect["after"].strip():
                raise ValueError("changed effect has identical endpoints")
            for kind, refs in allowed.items():
                if not isinstance(effect[kind], list) or any(
                    not isinstance(r, str) or r not in refs for r in effect[kind]
                ):
                    raise ValueError(f"unknown {kind} citation")
            if side == "world" and not any(
                set(effect[k]) & set(payload["material_delta"][k]) for k in ("claims", "evidence")
            ):
                raise ValueError("world movement must cite changed material")
            changes = effect["parameter_changes"]
            if not isinstance(changes, list):
                raise ValueError("parameter_changes must be a list")
            axis_states = {
                k: {a["id"]: a for a in b["axes"]} for k, b in payload["user_estimates"].items()
            }
            for change in changes:
                if (
                    not isinstance(change, dict)
                    or set(change) != {"axis", "field", "before", "after"}
                    or change["axis"] not in effect["axes"]
                    or change["field"]
                    not in {
                        "mean",
                        "variance",
                        "rho",
                        "low",
                        "high",
                        "description",
                        "covariance",
                        "axis",
                    }
                ):
                    raise ValueError("invalid parameter change citation")
                for endpoint in ("before", "after"):
                    axis = axis_states[endpoint].get(change["axis"])
                    actual = (
                        axis if change["field"] == "axis" else (axis or {}).get(change["field"])
                    )
                    if change[endpoint] != actual:
                        raise ValueError("cited parameter change does not match recorded state")
                if change["before"] == change["after"]:
                    raise ValueError("cited parameter did not change")
            before_answers = {a["ref"] for a in payload["user_estimates"]["before"]["answers"]}
            if side == "user" and not (changes or set(effect["answers"]) - before_answers):
                raise ValueError("user movement needs verified parameter changes or new answers")
            if (
                side == "user"
                and changes
                and all(c["field"] == "rho" for c in changes)
                and not (set(effect["answers"]) - before_answers)
                and payload["user_estimates"]["before"]["action"]
                == payload["user_estimates"]["after"]["action"]
            ):
                raise ValueError(
                    "rho-only drift without an observed answer or gate change is not verified user movement"
                )
    for gap in value["blocking_gaps"]:
        if (
            not isinstance(gap, dict)
            or set(gap) != {"side", "description", "reason"}
            or gap["side"] not in ("world", "user")
            or not _text(gap["description"])
            or not _text(gap["reason"])
        ):
            raise ValueError("invalid blocking gap")
    return value


def validate_sides(raw_value, payload):
    """Retain a valid side when the other side contains an unsupported model assertion."""
    if not isinstance(raw_value, dict):
        raise ValueError("audit must be an object")
    safe = deepcopy(raw_value)
    errors = {}
    for side in ("world", "user"):
        other = "user" if side == "world" else "world"
        probe = deepcopy(raw_value)
        probe[other] = {"status": "unknown", "reason": "validation placeholder", "effects": []}
        try:
            validate(probe, payload)
        except (ValueError, TypeError, KeyError) as exc:
            errors[side] = str(exc)
            safe[side] = {
                "status": "unknown",
                "reason": "invalid side assessment: " + str(exc),
                "effects": [],
            }
    return validate(safe, payload), errors


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def unknown(round_no, reason):
    return {
        "round": round_no,
        "version": PROMPT_VERSION,
        "world": {"status": "unknown", "reason": reason, "effects": []},
        "user": {"status": "unknown", "reason": reason, "effects": []},
        "blocking_gaps": [],
        "coverage_unknown": True,
    }


def streak(rows, side="joint"):
    if side not in ("world", "user", "joint"):
        raise ValueError("unknown convergence side")
    count, last = 0, None
    for row in reversed(rows):
        if last is not None and row["round"] != last - 1:
            break
        sides = ("world", "user") if side == "joint" else (side,)
        if any(row[s]["status"] != "stable" for s in sides):
            break
        count += 1
        last = row["round"]
    return count


def candidate(rows, required=2):
    counts = {s: streak(rows, s) for s in ("world", "user", "joint")}
    status = "unverified" if not rows else "moving"
    if rows and any(rows[-1][s]["status"] == "unknown" for s in ("world", "user")):
        status = "unverified"
    elif counts["joint"] >= required:
        tail = rows[-required:]
        status = (
            "unverified"
            if any(r["coverage_unknown"] for r in tail)
            else "joint_stalled"
            if any(r["blocking_gaps"] for r in tail)
            else "joint_candidate"
        )
    return {"status": status, "streaks": counts, "required": required, "shadow_only": True}


class ConvergenceAuditor:
    def __init__(self, model):
        self.model = model

    def assess(self, previous, current, query, context=""):
        if (
            not current["valid"]
            or not previous
            or not previous["valid"]
            or current["round"] != previous["round"] + 1
        ):
            return unknown(current["round"], "baseline, failed, or nonadjacent transition")
        payload, maps = transition_payload(previous, current, query, context)
        result = None
        try:
            with action_scope(
                getattr(self.model, "observer", None),
                "convergence.audit",
                round=current["round"],
                prompt_version=PROMPT_VERSION,
            ):
                # No recursive repairs: audit latency is bounded by one model run. An invalid
                # answer is unknown, never evidence of convergence, and leaves the main loop alone.
                raw_value = extract_json(self.model.run(render_convergence_prompt(payload)))
                result, validation_errors = validate_sides(raw_value, payload)
        except Exception as exc:
            row = unknown(current["round"], "audit failed: " + type(exc).__name__)
            row["error"] = str(exc)
        else:
            row = {"round": current["round"], "version": PROMPT_VERSION, **result}
            if validation_errors:
                row["validation_errors"] = validation_errors
        row["graph_delta"] = graph_delta(
            previous["graph"]["projection"], current["graph"]["projection"]
        )
        row["material_delta"] = payload["material_delta"]
        row["reference_maps"] = maps
        return row

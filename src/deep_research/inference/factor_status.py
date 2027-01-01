"""Canonical factor states and evidence-bound update guards."""

from copy import deepcopy
import logging
import math

FACTOR_STATUSES = ("askable", "need_research", "unavailable", "confirmed", "irrelevant")
LEGACY_STATUS_MAP = {"deferred": "need_research"}
EXCLUDED_FROM_ASK = ("confirmed", "irrelevant", "unavailable")
EXCLUDED = frozenset(EXCLUDED_FROM_ASK)  # Legacy scorer compatibility.
STATUSES = frozenset(FACTOR_STATUSES)
UNRESOLVED = ("askable", "need_research")


def normalize_status(value):
    value = LEGACY_STATUS_MAP.get(value, value) if isinstance(value, str) else value
    if value not in FACTOR_STATUSES:
        raise ValueError("Invalid factor status: " + str(value))
    return value


def can_ask(status):
    return normalize_status(status) == "askable"


def can_research(status):
    return normalize_status(status) in UNRESOLVED


def normalize(factors):
    out = deepcopy(factors)
    for f in out:
        f["status"] = normalize_status(f["status"])
        if f["status"] == "unavailable":
            f["rho"] = 0.0
    return out


def _rho(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def guard_updates(prior, wire, new_user_answers):
    """Research can unlock answerability, never rewrite or manufacture user facts."""
    out = deepcopy(wire)
    if new_user_answers:
        return out
    old = {f["id"]: f for f in normalize(prior)}
    log = logging.getLogger(__name__)

    def blocked(field, fid, reason):
        log.warning("research_guard blocked field=%s factor=%s reason=%s", field, fid, reason)

    for patch in out.get("refine_factors", []):
        blocked("refine_factors", patch.get("id"), "research cannot refine private factors")
    out["refine_factors"] = []
    additions = []
    for f in out.get("add_factors", []):
        if (
            normalize_status(f.get("status")) not in UNRESOLVED
            or f.get("fixed_value") is not None
            or f.get("known_conditions")
        ):
            blocked(
                "add_factors",
                f.get("id"),
                "new research factor must be unresolved without user facts",
            )
        else:
            additions.append(f)
    out["add_factors"] = additions
    kept = []
    for patch in out.get("updates", []):
        f = old.get(patch["id"])
        if f is None:
            raise ValueError("Unknown factor update: " + patch["id"])
        if f["status"] in ("confirmed", "unavailable"):
            blocked("updates", patch["id"], "protected_status")
            continue
        target = normalize_status(patch.get("status", f["status"]))
        if target == "irrelevant":
            allowed = {"id", "status", "reason"}
        elif f["status"] == "need_research" and target in UNRESOLVED:
            allowed = {"id", "status", "rho", "reason"}
        else:
            allowed = {"id"}
        clean = {k: v for k, v in patch.items() if k in allowed}
        if "status" in clean:
            clean["status"] = target
        if "rho" in clean and (
            not _rho(clean["rho"]) or not _rho(f.get("rho")) or clean["rho"] < f["rho"]
        ):
            del clean["rho"]
        if clean != patch:
            blocked("updates", patch["id"], "research_update_whitelist")
        if set(clean) - {"id", "reason"}:
            kept.append(clean)
    out["updates"] = kept
    return out


def conditional_assumptions(factors, researched_unresolved=()):
    return [
        dict(
            id=f["id"],
            description=f["description"],
            options=f.get("options", []),
            known_conditions=f.get("known_conditions", []),
            reason=f.get("reason", ""),
        )
        for f in factors
        if normalize_status(f["status"]) == "unavailable"
        or (f["id"] in researched_unresolved and can_research(f["status"]))
    ]


def validate_reopened_support(status, previous, parameters):
    """Reopening must not replace uncertainty with an unknown placeholder.

    A substantive value can remain common when known facts coexist with a
    provisional preference or an unresolved external applicability condition.
    Requiring different user facts in that case invents biography.
    """
    from .factor_values import is_unresolved_placeholder

    reopened = [
        key
        for key, item in status.items()
        if previous.get(key, {}).get("state") == "confirmed"
        and normalize_status(item.get("state")) in UNRESOLVED
    ]
    collapsed = [
        key
        for key in reopened
        if all(
            is_unresolved_placeholder(p["preferences"][key])
            for p in parameters["particles"]
            if p["weight"] > 0
        )
    ]
    if collapsed:
        raise ValueError(
            "Reopened unresolved factors lost all hypothesis contrasts: "
            + ", ".join(collapsed)
            + ". Restore material conditional alternatives in the existing finite support; "
            "do not invent actual answers or retain only a shared undecided placeholder."
        )


def validate_unresolved_support(status, parameters):
    """An unresolved missing value is not a resolved hypothetical condition.

    Unlike reopening validation, also catch legacy deferred axes on every update.
    This is a structural repair request, never a local fabrication of alternatives.
    """
    from .factor_values import is_unresolved_placeholder

    collapsed = [
        key
        for key, item in status.items()
        if normalize_status(item.get("state")) in UNRESOLVED
        and all(
            is_unresolved_placeholder(p["preferences"][key])
            for p in parameters["particles"]
            if p["weight"] > 0
        )
    ]
    if collapsed:
        raise ValueError(
            "Unresolved factors contain only missing-answer placeholders: "
            + ", ".join(collapsed)
            + ". Preserve the observation of indecision but represent material "
            "conditional alternatives; do not invent an actual answer."
        )


def validate_status(status, axes, payload):
    if not isinstance(status, dict) or set(status) != {a["id"] for a in axes}:
        raise ValueError("status must cover each factor exactly")
    for item in status.values():
        if normalize_status(item.get("state")) not in FACTOR_STATUSES:
            raise ValueError("invalid factor status")
        if not isinstance(item.get("reason"), str) or not item["reason"].strip():
            raise ValueError("factor status needs a reason")
        # Citations are optional audit metadata, not a hard gate or repair trigger.


def filter_deferred(raw, status):
    """Filter resolved/irrelevant factors; unresolved factors compete through rho and VOI."""
    if status is None:
        return raw, []
    excluded = [
        r
        for r in raw.get("issues", [])
        if any(
            status.get(axis, {}).get("state") in EXCLUDED_FROM_ASK
            for axis in r.get("axis_ids", [r.get("axis_id")])
        )
    ]
    return {**raw, "issues": [r for r in raw.get("issues", []) if r not in excluded]}, excluded

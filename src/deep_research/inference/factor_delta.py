"""Lossless sparse edits to finite user states; never infer missing values/weights."""

from copy import deepcopy


def normalize_factor_delta(delta):
    """Remove only identical string copies already supplied by shared_values.

    Conflicting values and malformed entries are left for normal validation.
    This changes serialization, not the resulting joint-state distribution.
    """
    result = deepcopy(delta)
    if not isinstance(result, dict) or not isinstance(result.get("shared_values"), dict):
        return result
    shared = result["shared_values"]
    rows = result.get("particles", [])
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("preferences"), dict):
            continue
        row["preferences"] = {
            key: value
            for key, value in row["preferences"].items()
            if not (isinstance(value, str) and key in shared and value == shared[key])
        }
    return result


def apply_factor_delta(prior, status, delta):
    delta = normalize_factor_delta(delta)
    allowed = {
        "axes",
        "remove_axes",
        "shared_values",
        "particles",
        "remove_particles",
        "factor_status",
        "explanation",
    }
    if not isinstance(delta, dict) or set(delta) - allowed:
        raise ValueError("unknown factor delta fields")
    if not isinstance(delta.get("explanation"), str) or not delta["explanation"].strip():
        raise ValueError("delta needs evidence explanation")
    axes = {a["id"]: deepcopy(a) for a in prior["axes"]}
    particles = {p["id"]: deepcopy(p) for p in prior["particles"]}
    statuses = deepcopy(status)
    for field, target in [("remove_axes", axes), ("remove_particles", particles)]:
        ids = delta.get(field, [])
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or not set(ids) <= target.keys():
            raise ValueError("invalid removals")
        for key in ids:
            del target[key]
            if field == "remove_axes":
                statuses.pop(key, None)
                for p in particles.values():
                    p["preferences"].pop(key, None)
    for field, target, required in [
        ("axes", axes, {"id", "description", "low", "high", "rho"}),
        ("particles", particles, {"id", "preferences", "weight"}),
    ]:
        rows = delta.get(field, [])
        if not isinstance(rows, list):
            raise ValueError("edits must be lists")
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or "id" not in row or set(row) - required:
                raise ValueError("invalid edit fields")
            key = row["id"]
            if key in seen or key in delta.get("remove_" + field, []):
                raise ValueError("duplicate/conflicting edit")
            seen.add(key)
            if key not in target and set(row) != required:
                raise ValueError("new entries need all fields")
            old = target.get(key, {})
            updated = {**old, **deepcopy(row)}
            if field == "particles":
                updated["preferences"] = {
                    **old.get("preferences", {}),
                    **deepcopy(row.get("preferences", {})),
                }
            target[key] = updated
    shared = delta.get("shared_values", {})
    if not isinstance(shared, dict) or not set(shared) <= axes.keys():
        raise ValueError("shared values reference unknown factors")
    for row in delta.get("particles", []):
        if set(row.get("preferences", {})) & shared.keys():
            raise ValueError("shared and per-state values conflict")
    for p in particles.values():
        p["preferences"].update(deepcopy(shared))
    changes = delta.get("factor_status", {})
    if not isinstance(changes, dict) or not set(changes) <= axes.keys():
        raise ValueError("status references unknown factors")
    statuses.update(deepcopy(changes))
    # Caller validates complete distribution, support budget and quoted user evidence
    # before committing. No normalization, guessed coordinates or implicit priors.
    return {"axes": list(axes.values()), "particles": list(particles.values())}, statuses

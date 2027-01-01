"""Atomic parameter updates and explicit semantic refinements; no state generation."""

from copy import deepcopy


def apply_update(prior, wire):
    wire = deepcopy(wire)
    old_by_id = {f["id"]: f for f in prior}
    ordinary = []
    for patch in wire.get("updates", []):
        old = old_by_id.get(patch["id"])
        semantic = set(patch) - {"id", "mean", "std", "rho", "status", "fixed_value", "reason"}
        changed = old is not None and any(k not in old or patch[k] != old[k] for k in semantic)
        required = {
            "id",
            "description",
            "mode",
            "mean",
            "std",
            "rho",
            "status",
            "fixed_value",
            "reason",
        }
        required |= (
            {"unit", "scope", "transform", "cutpoints"}
            if patch.get("mode") == "numeric"
            else {"options"}
        )
        if changed and required <= patch.keys():
            # Full records occasionally arrive in updates. Preserve their exact
            # decoder/parameters; retain already-known conditions if omitted.
            patch.setdefault("known_conditions", deepcopy(old.get("known_conditions", [])))
            wire.setdefault("refine_factors", []).append(patch)
        else:
            ordinary.append(patch)
    wire["updates"] = ordinary
    # A complete refinement supersedes the same response's ordinary patch.
    # Duplicate entries within either list remain invalid.
    replacements = {f["id"] for f in wire.get("refine_factors", [])}
    seen_updates = set()
    for patch in wire.get("updates", []):
        if patch["id"] in seen_updates:
            raise ValueError("Repeated factor update")
        seen_updates.add(patch["id"])
    wire["updates"] = [p for p in wire.get("updates", []) if p["id"] not in replacements]
    old = {f["id"]: f for f in prior}
    for patch in wire["updates"]:
        current = old.get(patch["id"])
        if (
            current
            and patch.get("status", current["status"]) == "confirmed"
            and patch.get("fixed_value", current.get("fixed_value")) is not None
        ):
            expected = len(current["options"]) if current["mode"] == "nominal" else 1
            if any(len(patch.get(k, current[k])) != expected for k in ["mean", "std"]):
                # Fixed values override sampling. Retain the last valid dormant
                # coordinates, never broadcast or invent a category posterior.
                patch["mean"] = deepcopy(current["mean"])
                patch["std"] = deepcopy(current["std"])
    factors = deepcopy(prior)
    indices = {f["id"]: i for i, f in enumerate(factors)}
    seen = set()
    for patch in wire.get("updates", []):
        key = patch["id"]
        if key in seen or key not in indices:
            raise ValueError("Unknown or repeated factor update")
        extra = set(patch) - {"id", "mean", "std", "rho", "status", "fixed_value", "reason"}
        if any(
            k not in factors[indices[key]] or patch[k] != factors[indices[key]][k] for k in extra
        ):
            raise ValueError("Meaning changes require a complete refine_factors entry")
        if "status" in patch and patch["status"] != "confirmed" and "fixed_value" not in patch:
            patch["fixed_value"] = None
        seen.add(key)
        factors[indices[key]].update(deepcopy(patch))
    for replacement in wire.get("refine_factors", []):
        key = replacement["id"]
        if key in seen or key not in indices:
            raise ValueError("Unknown or repeated refinement")
        prev = factors[indices[key]]
        merged = deepcopy(replacement)
        for inherit in ("description", "mode", "status", "rho", "reason"):
            merged.setdefault(inherit, deepcopy(prev.get(inherit)))
        merged.setdefault(
            "fixed_value",
            None if merged.get("status") != "confirmed" else deepcopy(prev.get("fixed_value")),
        )
        merged.setdefault("known_conditions", [])
        if merged.get("mode") != "numeric":
            merged.setdefault("options", deepcopy(prev.get("options")))
        if "mean" not in merged or "std" not in merged:
            from .gaussian_model import fill_default_priors

            fill_default_priors([merged])
        required = {
            "id",
            "description",
            "mode",
            "mean",
            "std",
            "rho",
            "status",
            "fixed_value",
            "reason",
            "known_conditions",
        }
        required |= (
            {"unit", "scope", "transform", "cutpoints"}
            if merged["mode"] == "numeric"
            else {"options"}
        )
        if not required <= merged.keys():
            raise ValueError(
                "Semantic refinement needs complete parameters and decoder; no inherited old coordinates"
            )
        known = merged["known_conditions"]
        if not isinstance(known, list) or any(
            not isinstance(x, str) or not x.strip() for x in known
        ):
            raise ValueError(
                "known_conditions must be a list of explicit user-supported conditions"
            )
        merged["known_conditions"] = list(dict.fromkeys(prev.get("known_conditions", []) + known))
        seen.add(key)
        factors[indices[key]] = merged
    for f in wire.get("add_factors", []):
        if f["id"] in indices:
            raise ValueError("New factor ID collides with existing factor")
        item = deepcopy(f)
        from .gaussian_model import fill_default_priors

        fill_default_priors([item])
        indices[item["id"]] = len(factors)
        factors.append(item)
    return factors

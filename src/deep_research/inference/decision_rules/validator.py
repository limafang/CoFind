"""Rule domains and validation; no sampling or model calls."""

from collections import Counter
from itertools import product
from typing import Any

from .schema import RuleValidationError, structural_errors


def normalize_factors(raw_factors: Any) -> list[dict[str, Any]]:
    """Accept either list[dict] or dict[id, dict]."""
    if isinstance(raw_factors, list):
        return raw_factors
    if isinstance(raw_factors, dict):
        out = []
        for fid, f in raw_factors.items():
            item = dict(f)
            item.setdefault("id", fid)
            out.append(item)
        return out
    raise TypeError(f"Unsupported factors type: {type(raw_factors)}")


def get_factor_domain(f: dict[str, Any]) -> list[str]:
    """Preserve option indices even when the belief is conditioned on a fixed value."""
    domain = [str(x) for x in (f.get("options") or f.get("domain") or [])]
    fixed = f.get("fixed_value")
    if f.get("status") == "confirmed" and fixed is not None and str(fixed) not in domain:
        domain.append(str(fixed))
    return domain


def expand_matrix_decisions(table, factors):
    """Compile matrix cells into the existing mutually exclusive rule representation."""
    if not isinstance(table, dict) or not isinstance(table.get("decisions"), list):
        return table
    if not any(isinstance(d, dict) and "map" in d for d in table["decisions"]):
        return table
    domains = {f["id"]: get_factor_domain(f) for f in factors if f.get("status") != "irrelevant"}
    errors = structural_errors(table, domains)
    if errors:
        raise RuleValidationError(errors)
    decisions = []
    has_matrix = False
    for decision in table["decisions"]:
        if "map" not in decision:
            decisions.append(decision)
            continue
        has_matrix = True
        deps = decision["depends_on"]
        matrix = decision["map"]
        if len(deps) == 2:
            if all(row == matrix[0] for row in matrix):
                deps, matrix = deps[1:], matrix[0]
            elif all(len(set(row)) == 1 for row in matrix):
                deps, matrix = deps[:1], [row[0] for row in matrix]
        cells = matrix if len(deps) == 1 else [cell for row in matrix for cell in row]
        counts = Counter(cells)
        if len(counts) == 1:
            continue
        default = max(counts, key=lambda index: (counts[index], -index))
        rules = [
            {"when": dict(zip(deps, values)), "action": index}
            for values, index in zip(product(*(domains[fid] for fid in deps)), cells)
            if index != default
        ]
        compiled = {key: value for key, value in decision.items() if key != "map"}
        decisions.append(dict(compiled, depends_on=deps, rules=rules, default_action=default))
    return dict(table, decisions=decisions)


def build_slim_prompt_payload(raw_input: dict[str, Any]) -> dict[str, Any]:
    """Strip mean/std/rho/reason and irrelevant factors before calling the LLM."""
    slim_factors = []
    for f in normalize_factors(raw_input["factors"]):
        if f.get("status") == "irrelevant":
            continue
        domain = get_factor_domain(f)
        item = {
            "id": f["id"],
            "description": f.get("description", ""),
            "status": f.get("status", "askable"),
            "domain_len": len(domain),
            "domain": domain,
        }
        if f.get("status") == "confirmed":
            item["fixed_value"] = f["fixed_value"]
        slim_factors.append(item)
    findings = raw_input.get("findings", "")
    if isinstance(findings, list):
        findings = [
            {"id": c["id"], "statement": c["statement"]} if isinstance(c, dict) else c
            for c in findings
        ]
    plan = raw_input.get("current_plan")
    slim_plan = None
    if isinstance(plan, dict):
        slim_plan = {
            "status": plan.get("status", ""),
            "current_focus": plan.get("current_focus", ""),
            "goals": [
                {
                    k: g.get(k, "")
                    for k in ("id", "text", "status", "assessment")
                    if g.get(k) is not None
                }
                for g in plan.get("goals", [])
                if isinstance(g, dict)
            ],
        }
    payload = {
        "query": raw_input.get("query", ""),
        "public_context": raw_input.get("public_context", ""),
        "history": raw_input.get("history", []),
        "findings": findings,
        "factors": slim_factors,
    }
    if slim_plan is not None:
        payload["current_plan"] = slim_plan
    return payload


# ---------------------------------------------------------------------------
# 2. Strict Rule-Table Validator (zero silent fallback)
# ---------------------------------------------------------------------------


def validate_rule_table(
    table: dict[str, Any],
    factors: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Any error means the table must not be scored."""
    try:
        table = expand_matrix_decisions(table, factors)
    except RuleValidationError as exc:
        return exc.errors, []
    shape_errors = structural_errors(table)
    if shape_errors:
        return shape_errors, []
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(table, dict):
        return ["Top-level output must be a JSON object."], warnings

    decisions = table.get("decisions")
    excluded = table.get("excluded_factors", [])
    if not isinstance(decisions, list):
        errors.append("Missing or non-list field: 'decisions'.")
        return errors, warnings
    if not isinstance(excluded, list):
        errors.append("Non-list field: 'excluded_factors'.")
        excluded = []

    active_map: dict[str, dict[str, Any]] = {}
    domain_map: dict[str, list[str]] = {}
    unconfirmed_ids: set[str] = set()

    for f in factors:
        if f.get("status") == "irrelevant":
            continue
        fid = f["id"]
        active_map[fid] = f
        domain_map[fid] = get_factor_domain(f)
        if f.get("status") != "confirmed":
            unconfirmed_ids.add(fid)

    seen_decision_ids: set[str] = set()
    used_factors: set[str] = set()

    for idx, dec in enumerate(decisions):
        did = dec.get("id", f"<decisions[{idx}]>")
        if did in seen_decision_ids:
            errors.append(f"Duplicate decision id: '{did}'.")
        seen_decision_ids.add(did)

        depends_on = dec.get("depends_on")
        actions = dec.get("actions")
        rules = dec.get("rules")
        default_action = dec.get("default_action")

        if not isinstance(depends_on, list):
            errors.append(f"[{did}] 'depends_on' must be a list.")
            continue
        if (
            not isinstance(actions, list)
            or not actions
            or not all(isinstance(a, str) and a.strip() for a in actions)
        ):
            errors.append(f"[{did}] 'actions' must be a non-empty list of strings.")
            continue
        if type(default_action) is not int or not (0 <= default_action < len(actions)):
            errors.append(
                f"[{did}] 'default_action'={default_action!r} out of range [0, {len(actions) - 1}]."
            )
        if not isinstance(rules, list):
            errors.append(f"[{did}] 'rules' must be a list.")
            continue

        if len(depends_on) != len(set(depends_on)):
            errors.append(f"[{did}] Duplicate factor IDs in depends_on: {depends_on}")
        dep_set = set(depends_on)
        for fid in depends_on:
            if fid not in active_map:
                errors.append(f"[{did}] Unknown or irrelevant factor in depends_on: '{fid}'.")
            else:
                used_factors.add(fid)
                if active_map[fid].get("status") == "confirmed":
                    warnings.append(
                        f"[{did}] Confirmed factor '{fid}' listed in depends_on (constant)."
                    )

        reachable_actions = {default_action} if type(default_action) is int else set()
        for r_idx, rule in enumerate(rules):
            if not isinstance(rule, dict):
                errors.append(f"[{did}] Rule #{r_idx} must be an object.")
                continue
            when = rule.get("when")
            act = rule.get("action")
            if not isinstance(when, dict):
                errors.append(f"[{did}] Rule #{r_idx} missing dict 'when'.")
                continue
            if type(act) is not int or not (0 <= act < len(actions)):
                errors.append(
                    f"[{did}] Rule #{r_idx} action={act!r} out of range [0, {len(actions) - 1}]."
                )
            else:
                reachable_actions.add(act)

            for fid, val in when.items():
                if fid not in dep_set:
                    errors.append(
                        f"[{did}] Rule #{r_idx} references '{fid}' not declared in depends_on."
                    )
                    continue
                if fid not in domain_map:
                    continue
                domain = domain_map[fid]
                if type(val) is int and not 0 <= val < len(domain):
                    errors.append(
                        f"[{did}] Rule #{r_idx} index {val} for '{fid}' out of range [0, {len(domain) - 1}]."
                    )
                elif type(val) is str and val not in domain:
                    errors.append(
                        f"[{did}] Rule #{r_idx} value {val!r} for '{fid}' not in domain {domain}."
                    )

        if len(depends_on) > 0 and len(reachable_actions) <= 1:
            warnings.append(
                f"[{did}] Declares depends_on={depends_on} but all rules map to a single action."
            )

    excluded_ids: set[str] = set()
    for item in excluded:
        fid = item.get("factor_id")
        reason = str(item.get("reason", "")).strip()
        if fid not in active_map:
            warnings.append(f"excluded_factors mentions unknown/irrelevant factor '{fid}'.")
            continue
        if not reason:
            warnings.append(f"excluded_factors entry '{fid}' has empty reason.")
        excluded_ids.add(fid)

    overlap = used_factors & excluded_ids
    if overlap:
        warnings.append(
            f"Factors appear in both depends_on and excluded_factors: {sorted(overlap)}."
        )

    return errors, warnings

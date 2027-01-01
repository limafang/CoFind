"""One immutable decision table per set of research findings."""

from copy import deepcopy
import math
from .impact import classify
from .scoring import marginal


def distribution(options, masses):
    if isinstance(masses, list):
        masses = dict(enumerate(masses))
    if not isinstance(masses, dict):
        return None
    values = dict.fromkeys(options, 0.0)
    for key, value in masses.items():
        try:
            index, mass = int(key), float(value)
        except (ValueError, TypeError, OverflowError):
            continue
        if 0 <= index < len(options) and math.isfinite(mass) and mass > 0:
            values[options[index]] += mass
    total = sum(values.values())
    if total and math.isfinite(total):
        return {k: v / total for k, v in values.items()}


def update_projection(previous, before, factors, projections):
    out = {}
    for f in factors:
        if f["status"] != "confirmed":
            continue
        i = f["id"]
        old = before.get(i)
        mass = distribution(f["options"], projections.get(i))
        if not mass and old and old["options"] == f["options"]:
            if (old["mean"], old["std"]) != (f["mean"], f["std"]):
                mass = marginal(dict(f, status="askable", fixed_value=None))
            elif i not in projections and old.get("fixed_value") == f["fixed_value"]:
                mass = previous.get(i)
        if mass:
            out[i] = mass
    return out


def resolve(model, slim, factors, generate, integrate):
    seen = getattr(model, "_seen_findings", set())
    statements = {" ".join(str(x["statement"]).split()) for x in slim["findings"]}
    new = statements - seen - {""}
    cached = hasattr(model, "_epoch_table") and not new
    current = {f["id"]: f for f in factors}
    if not cached:
        raw = generate()
        table = deepcopy(raw["normalized_rules"]["decisions"])
        tags = classify(model, table, factors)
        domains = {i: (f["mode"], tuple(f["options"])) for i, f in current.items()}
        model._epoch_table = table, tags, domains
        model._seen_findings = seen | new
    table, tags, domains = model._epoch_table
    posterior = getattr(model, "_confirmed_projection", {})
    active, retired = [], {}
    for d in table:
        for i in d["depends_on"]:
            f = current.get(i)
            if not f or f["status"] == "irrelevant":
                retired[d["id"]] = [i, "inactive"]
                break
            if (f["mode"], tuple(f["options"])) != domains[i]:
                retired[d["id"]] = [i, "changed domain"]
                break
            if f["status"] == "confirmed" and not posterior.get(i):
                retired[d["id"]] = [i, "outside or unmapped"]
                break
        else:
            active.append(d)
    if (
        cached
        or retired
        or any(current[i]["status"] == "confirmed" for d in active for i in d["depends_on"])
    ):
        raw = integrate(dict(decisions=deepcopy(active)), posterior)
    raw["rule_table_source"] = "conditioned_cache" if cached else "full"
    raw["conditioning"] = dict(retired=retired, posterior=posterior, new_findings=len(new))
    return raw, cached, tags


def dispatch(raw, threshold, streak, covered):
    audit = raw["selection_audit"]
    weights = audit["weights"]
    priorities = {}
    for row in raw["factor_scores"]:
        i = row["factor_id"]
        if not row["research_selected"] or i in covered or i in audit["chosen"]:
            continue
        priorities[i] = (1 - row["rho"]) * sum(
            weights[k] * v for k, v in row["delta_by_decision"].items()
        )
    research = max(priorities.values(), default=0.0)
    ask_single = audit.get("max_single_ask", 0.0)
    net_gain = audit.get("net_gain", 0.0)
    streak_penalty = 0.04 * streak
    if not audit["chosen"] or net_gain <= 0.0:
        reason = "no_question"
    elif net_gain <= streak_penalty:
        reason = "opportunity_cost"
    elif ask_single <= research:
        reason = "research_priority"
    else:
        reason = "ask_priority"
    return dict(
        action="ask" if reason == "ask_priority" else "research",
        ask=ask_single,
        net_gain=net_gain,
        joint_gain=audit["joint_gain"],
        research=research,
        priorities=priorities,
        streak=streak,
        cost=threshold + streak_penalty,
        reason=reason,
    )

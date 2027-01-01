"""Local exact sums; nominal marginals use deterministic numerical quadrature.

Noisy-or is a bounded sensitivity heuristic, not a probability of independent
decision events, not duplicate invariant, and not expected task utility.
"""

import math
from copy import deepcopy
from itertools import product
from bisect import bisect_left
from itertools import accumulate
from .quadrature import hermgauss
from ..factor_status import can_ask, can_research
from .schema import RuleValidationError, structural_errors
from .validator import expand_matrix_decisions, get_factor_domain, validate_rule_table


def normalize_rule_values(table, factors):
    """Resolve indices and preserve the legacy unique exact-prefix normalization."""
    out = deepcopy(expand_matrix_decisions(table, factors))
    audit = []
    domains = {f["id"]: get_factor_domain(f) for f in factors}
    for d in out.get("decisions", []):
        for r in d.get("rules", []):
            for fid, value in r.get("when", {}).items():
                domain = domains.get(fid, [])
                if type(value) is int:
                    if not 0 <= value < len(domain):
                        raise RuleValidationError(
                            [
                                f"[{d['id']}] index {value} for '{fid}' out of range [0, {len(domain) - 1}]."
                            ]
                        )
                    r["when"][fid] = domain[value]
                    audit.append(
                        dict(
                            decision=d["id"],
                            factor=fid,
                            original=value,
                            resolved=domain[value],
                            method="0-based option index",
                        )
                    )
                    continue
                if value in domain or not isinstance(value, str) or len(value.split()) < 3:
                    continue
                matches = [v for v in domain if v.startswith(value + " ")]
                if len(matches) == 1:
                    r["when"][fid] = matches[0]
                    audit.append(
                        dict(
                            decision=d["id"],
                            factor=fid,
                            original=value,
                            resolved=matches[0],
                            method="unique exact word prefix",
                        )
                    )
    return out, audit


def cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def marginal(f):
    if f["status"] == "confirmed":
        return {f["fixed_value"]: 1.0}
    opts = f["options"]
    mu = f["mean"]
    sd = f["std"]
    if f["mode"] == "nominal":
        # Exchangeability gives exact uniform masses.
        if len(set(mu)) == len(set(sd)) == 1:
            masses = [1 / len(opts)] * len(opts)
        else:
            nodes, weights = hermgauss(32)
            masses = [
                sum(
                    w
                    * math.prod(
                        cdf((m + math.sqrt(2) * s * x - mu[j]) / sd[j])
                        for j in range(len(opts))
                        if j != k
                    )
                    for x, w in zip(nodes, weights)
                )
                / math.sqrt(math.pi)
                for k, (m, s) in enumerate(zip(mu, sd))
            ]
            total = math.fsum(masses)
            if not math.isfinite(total) or total <= 0 or not all(math.isfinite(x) for x in masses):
                raise ValueError("Nominal GH32 quadrature underflowed")
            masses = [x / total for x in masses]
    else:
        cuts = (
            f["cutpoints"]
            if f["mode"] == "numeric"
            else [j - len(opts) / 2 for j in range(1, len(opts))]
        )
        if f["mode"] == "numeric" and f.get("transform") == "log":
            cuts = [math.log(c) if c > 0 else -math.inf for c in cuts]
        ps = [0.0] + [cdf((c - mu[0]) / sd[0]) for c in cuts] + [1.0]
        masses = [b - a for a, b in zip(ps, ps[1:])]
    return dict(zip(opts, map(float, masses)))


def aggregate(values, mode):
    values = list(values)
    if not values:
        return 0.0
    if mode == "noisy_or":
        return 1 - math.prod(1 - v for v in values)
    if mode == "max":
        return max(values)
    if mode == "mean":
        return sum(values) / len(values)
    if mode == "sum":
        return sum(values)
    raise ValueError("Unknown aggregation: " + mode)


def action(d, values):
    return _match(d, values)[0]


def _match(d, values):
    for index, rule in enumerate(d["rules"]):
        if all(values[f] == v for f, v in rule["when"].items()):
            return rule["action"], index
    return d["default_action"], None


def halton(n, dim):
    """Deterministic QMC fallback only for large local products; never called exact."""
    primes = []
    i = 2
    while len(primes) < dim:
        if all(i % p for p in primes if p * p <= i):
            primes.append(i)
        i += 1
    out = [[0.0] * dim for _ in range(n)]
    for j, b in enumerate(primes):
        for k in range(n):
            v = 0.0
            den = 1.0
            idx = k + 1
            while idx:
                idx, r = divmod(idx, b)
                den *= b
                v += r / den
            out[k][j] = v
    return out


def local(d, probs, metric="evpi"):
    if metric not in ("evpi", "gini"):
        raise ValueError("Unknown decision metric: " + metric)
    deps = d["depends_on"]
    count = math.prod(len(probs[f]) for f in deps)
    k = len(d["actions"])
    keys = {f: list(probs[f]) for f in deps}
    joint = {f: [[0.0] * k for _ in probs[f]] for f in deps}
    totals = [0.0] * k
    rule_hits = [0.0] * len(d["rules"])
    if count <= 4096:
        indices = product(*(range(len(probs[f])) for f in deps))
        method = "exact local enumeration"
    else:
        n = 4096
        points = halton(n, len(deps))
        cums = {f: list(accumulate(probs[f].values())) for f in deps}
        indices = (
            [min(bisect_left(cums[f], point[j]), len(keys[f]) - 1) for j, f in enumerate(deps)]
            for point in points
        )
        method = "deterministic Halton QMC4096; approximate"
    for inds in indices:
        vals = {f: keys[f][i] for f, i in zip(deps, inds)}
        mass = math.prod(probs[f][vals[f]] for f in deps) if count <= 4096 else 1 / 4096
        a, rule_index = _match(d, vals)
        totals[a] += mass
        if rule_index is not None:
            rule_hits[rule_index] += mass
        for f, i in zip(deps, inds):
            joint[f][i][a] += mass
    if metric == "evpi":
        prior = max(0.0, 1.0 - max(totals))
        remaining = {
            f: max(0.0, 1.0 - sum(max(row) for row in matrix)) for f, matrix in joint.items()
        }
    else:
        prior = max(0.0, 1.0 - sum(x * x for x in totals))
        remaining = {}
        for f, matrix in joint.items():
            remaining[f] = sum(
                mass - sum(x * x for x in row) / mass for row in matrix if (mass := sum(row)) > 0
            )
    deltas = {
        f: prior - remain if prior - remain >= 1e-12 else 0.0 for f, remain in remaining.items()
    }
    return prior, deltas, totals, method, count, rule_hits


def _invariant_under_factor(decision, fid, domains):
    """Prove no action changes while holding all other factors fixed."""
    if not any(fid in rule["when"] for rule in decision["rules"]):
        return True
    others = [f for f in decision["depends_on"] if f != fid]
    if math.prod(len(domains[f]) for f in decision["depends_on"]) > 4096:
        # A sample with no changes cannot establish invariance of the full table.
        return False
    for values in product(*(domains[f] for f in others)):
        assignment = dict(zip(others, values))
        labels = set()
        for value in domains[fid]:
            assignment[fid] = value
            labels.add(decision["actions"][action(decision, assignment)])
            if len(labels) > 1:
                return False
    return True


def prune_redundant_rules(table, factors, *, lossless_only=False):
    """Propose a restricted repair with a proof over the possible discrete worlds.

    When lossless_only=True, only prunes dead rules/unused dependencies when every
    action declared on a pruned dead rule remains reachable via live rules or default
    (never silently discarding a shadowed distinct-action override).
    """
    try:
        candidate, _ = normalize_rule_values(table, factors)
    except RuleValidationError:
        return None
    errors, _ = validate_rule_table(candidate, factors)
    if errors:
        return None
    domains = {
        f["id"]: [f["fixed_value"]] if f["status"] == "confirmed" else get_factor_domain(f)
        for f in factors
        if f["status"] != "irrelevant"
    }
    changed = False
    for decision in candidate["decisions"]:
        deps = decision["depends_on"]
        if math.prod(len(domains[fid]) for fid in deps) > 4096:
            continue
        matches = [
            _match(decision, dict(zip(deps, values)))
            for values in product(*(domains[fid] for fid in deps))
        ]
        live = {index for _, index in matches if index is not None}
        actions = {index for index, _ in matches}
        if lossless_only:
            dead_actions = {
                rule["action"] for index, rule in enumerate(decision["rules"]) if index not in live
            }
            if not dead_actions.issubset(actions):
                return None
        if len(actions) == 1:
            if lossless_only and decision["rules"]:
                return None
            # A constant decision has an equivalent rule-free representation.
            decision["default_action"] = actions.pop()
            live.clear()
        rules = [rule for index, rule in enumerate(decision["rules"]) if index in live]
        used = {fid for rule in rules for fid in rule["when"]}
        new_deps = [fid for fid in deps if fid in used]
        changed |= rules != decision["rules"] or new_deps != deps
        decision["rules"], decision["depends_on"] = rules, new_deps
    return candidate if changed else None


def compute(
    table,
    factors,
    mode="noisy_or",
    threshold=0.12,
    cooldown=(),
    metric="evpi",
    rho_min=0.0,
    check_dead_rules=False,
    posterior=None,
):
    if metric not in ("evpi", "gini"):
        raise ValueError("Unknown decision metric: " + metric)
    if not 0 <= rho_min <= 1:
        raise ValueError("rho_min must be in [0, 1]")
    table = expand_matrix_decisions(table, factors)
    errors = structural_errors(table)
    if errors:
        raise RuleValidationError(errors)
    table, normalizations = normalize_rule_values(table, factors)
    errors, warnings = validate_rule_table(table, factors)
    active_ids = {f["id"] for f in factors if f["status"] != "irrelevant"}
    errors += [
        f"excluded_factors[{i}].factor_id unknown or irrelevant: {x['factor_id']}"
        for i, x in enumerate(table.get("excluded_factors", []))
        if x["factor_id"] not in active_ids
    ]
    if errors:
        raise RuleValidationError(errors)
    probs = {f["id"]: marginal(f) for f in factors if f["status"] != "irrelevant"}
    domains = {f["id"]: get_factor_domain(f) for f in factors if f["id"] in probs}
    if posterior:
        probs.update(posterior)
    confirmed = {f["id"]: f["fixed_value"] for f in factors if f["status"] == "confirmed"}
    decisions = []
    breakdown = {f["id"]: {} for f in factors}
    by_kind = {f["id"]: {"evidence_role": [], "next_research": []} for f in factors}
    for d in table["decisions"]:
        prior, delta, ap, method, count, rule_hits = local(d, probs, metric)
        kind = d.get("kind", "report_decision")
        noop = [
            fid
            for fid in d["depends_on"]
            if fid not in confirmed and delta[fid] == 0 and _invariant_under_factor(d, fid, domains)
        ]
        if check_dead_rules:
            if count <= 4096:
                for index, (rule, hit) in enumerate(zip(d["rules"], rule_hits)):
                    conflicts = any(
                        fid in confirmed and confirmed[fid] != v for fid, v in rule["when"].items()
                    )
                    positive_terms = all(
                        probs[fid].get(v, 0.0) > 0.0 for fid, v in rule["when"].items()
                    )
                    if hit == 0 and not conflicts and positive_terms:
                        errors.append(
                            f"[{d['id']}] Dead rule at index {index} (0-based): no first-match mass. "
                            "Reorder specific rules before broad rules, remove redundancy, or split the decision."
                        )
            for fid in noop:
                errors.append(
                    f"[{d['id']}] No-op dependency '{fid}': varying it never changes the action. "
                    "Model a separate decision or remove the dependency."
                )
        decisions.append(
            dict(
                id=d["id"],
                kind=kind,
                name=d["name"],
                depends_on=d["depends_on"],
                prior_dispersion=prior,
                action_distribution=dict(zip(d["actions"], ap)),
                method=method,
                local_combinations=count,
                rule_hits=rule_hits,
                noop_dependencies=noop,
            )
        )
        for f in factors:
            val = delta.get(f["id"], 0.0)
            breakdown[f["id"]][d["id"]] = val
            if kind in by_kind[f["id"]]:
                by_kind[f["id"]][kind].append(val)
    if errors:
        raise RuleValidationError(errors)
    cooldown_set = set(cooldown or ())
    rows = []
    for f in factors:
        delta = aggregate(breakdown[f["id"]].values(), mode)
        eligible = can_research(f["status"])
        rho = 0.0 if f["status"] == "unavailable" else f["rho"]
        blocked = f["id"] in cooldown_set
        important = eligible and delta > threshold
        selected = (
            important
            and can_ask(f["status"])
            and not blocked
            and (rho * delta) > threshold
            and rho >= rho_min
        )
        research_selected = important and not selected
        ask = rho * delta if selected else 0.0
        research = delta * max(1.0 - rho, 0.5 if blocked else 0.0) if research_selected else 0.0
        rows.append(
            dict(
                factor_id=f["id"],
                status=f["status"],
                rho=rho,
                delta=delta,
                ask_score=ask,
                research_score=research,
                eligible=eligible,
                important=important,
                selected=selected,
                research_selected=research_selected,
                cooldown_blocked=blocked,
                delta_by_decision=breakdown[f["id"]],
                delta_by_kind={k: aggregate(vs, mode) for k, vs in by_kind[f["id"]].items()},
            )
        )
    rows.sort(key=lambda x: (-x["ask_score"], -x["delta"]))
    return dict(
        method="local sums + GH32 nominal quadrature (uniform exact)",
        aggregation=mode,
        normalized_rules=table,
        rule_value_normalizations=normalizations,
        threshold=threshold,
        metric=metric,
        rho_min=rho_min,
        decision_priors=decisions,
        factor_marginals=probs,
        factor_scores=rows,
        warnings=warnings,
        prior_dispersion=aggregate((d["prior_dispersion"] for d in decisions), mode),
        limitations=[
            "noisy_or is not duplicate invariant",
            "max/noisy_or are sensitivity surrogates, not task-utility VOI",
            "nominal GH32 and large-domain QMC are numerical approximations",
        ],
    )

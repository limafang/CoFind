"""Select single factors and pairs using weights keyed by decision ID."""

import math
from itertools import combinations
from collections import defaultdict


def agg(gs):
    return 1 - math.prod(1 - g for g in gs)


def changed(z, p, i):
    other = next(k for k in z["depends_on"] if k != i)
    for value, mass in p[other].items():
        if mass <= 0:
            continue
        acts = set()
        for val, m in p[i].items():
            if m <= 0:
                continue
            both = {i: val, other: value}
            idx = next(
                (
                    rr["action"]
                    for rr in z["rules"]
                    if all(both[k] == v for k, v in rr["when"].items())
                ),
                z["default_action"],
            )
            acts.add(z["actions"][idx])
        if len(acts) > 1:
            return True
    return False


def join(ids):
    return " ".join(ids)


def run(t, n, r, fs, cap, w, pairing, exact=False, *, tau):
    Q = {x["axis_id"]: x for x in r["question_scores"]}
    allowed = {i for i, q in Q.items() if q["status"] == "askable" and not q["cooldown_blocked"]}
    T = r["rule_table"]["decisions"]
    risks = {z["id"]: z["prior_dispersion"] for z in r["rule_voi"]["decision_priors"]}
    wt = w
    units = {}
    ps = defaultdict(list)
    diags = []
    gains = {}
    for i, q in Q.items():
        a = agg(wt[k] * u for k, u in q["per_decision_delta"].items())
        g = q["rho"] * a
        gains[i] = g
        if i in allowed and g > tau:
            units[i,] = g
    for z in T:
        if len(z["depends_on"]) != 2:
            continue
        i, j = sorted(z["depends_on"])
        k = z["id"]
        rho, sig = Q[i]["rho"], Q[j]["rho"]
        risk = risks[k]
        da, db = [Q[h]["per_decision_delta"][k] for h in (i, j)]
        raw = rho * sig * risk + rho * (1 - sig) * da + (1 - rho) * sig * db
        alt = rho * da + sig * db + rho * sig * (risk - da - db)
        assert abs(alt - raw) < 1e-10 and -1e-9 <= raw <= risk + 1e-8
        p = r["rule_voi"]["factor_marginals"]
        real = changed(z, p, i) and changed(z, p, j)
        can = real and {i, j} <= allowed
        if can:
            ps[i, j].append(wt[k] * raw)
        diags.append(
            dict(
                task=t,
                step=n,
                decision=z["name"],
                id=k,
                tag=z["id"],
                a=i,
                b=j,
                rho_a=rho,
                rho_b=sig,
                status_a=Q[i]["status"],
                status_b=Q[j]["status"],
                delta_a=da,
                delta_b=db,
                risk=risk,
                G=raw,
                G_weighted=raw * wt[k],
                best_single=max(rho * da, sig * db) * wt[k],
                increment=(raw - max(rho * da, sig * db)) * wt[k],
                synergy=(raw - rho * da - sig * db) * wt[k],
                active_axes=int(real),
                can_pair=int(can),
            )
        )
    if pairing:
        for ij, vs in ps.items():
            val = vs[0] if len(vs) == 1 else agg(vs)
            if val > tau:
                units[ij] = val
    ranking = sorted(units, key=lambda u: (-units[u], len(u)))
    choice = []
    used = set()
    if exact:
        # Compare feasible disjoint groups by expected joint risk reduction, once per decision.
        # If both factors in a decision are selected, score it jointly even if entered as two singles.
        valbest = raw_best = 0.0
        for size in range(1, min(cap, len(ranking)) + 1):
            for sub in combinations(ranking, size):
                ids = [i for u in sub for i in u]
                S = set(ids)
                if len(ids) > cap or len(ids) != len(S):
                    continue
                val = 0.0
                for z in T:
                    key = z["id"]
                    inter = S.intersection(z["depends_on"])
                    if len(inter) == 1:
                        i = next(iter(inter))
                        val += wt[key] * Q[i]["rho"] * Q[i]["per_decision_delta"][key]
                    if len(inter) == 2:
                        val += next(x["G_weighted"] for x in diags if x["id"] == key)
                net = val - tau * len(S)
                if net > 0 and (
                    net > valbest + 1e-12 or (abs(net - valbest) <= 1e-12 and len(ids) < len(used))
                ):
                    valbest = net
                    raw_best = val
                    choice = list(sub)
                    used = S
    else:
        for u in ranking:
            if len(used) + len(u) <= cap and not used.intersection(u):
                used.update(u)
                choice.append(u)
    picked = [i for u in choice for i in u]
    assert len(picked) == len(set(picked)) <= cap
    for x in diags:
        ij = (x["a"], x["b"])
        x.update(
            candidate=int(ij in units),
            picked=int(ij in choice),
            together=int(set(ij) <= used),
            rank=ranking.index(ij) + 1 if ij in ranking else "",
            single_a=gains[ij[0]],
            single_b=gains[ij[1]],
        )
    if exact:
        r["joint_gain"] = raw_best
        r["net_gain"] = valbest
        r["max_single_ask"] = max((gains[i] for i in picked), default=0.0)
    return picked, diags, " ".join("+".join(u) for u in choice), ranking, units

"""Choose one or two existing questions, charging each and allowing partial replies.

For two clarity events with marginals p and q, their joint probability lies in
[max(0,p+q-1), min(p,q)]. Use the worst expected gain over that interval rather
than assuming that answering the two questions is independent.
"""

from itertools import combinations


def select_questions(score, catalog, views, *, max_questions=2):
    if type(max_questions) is not int or max_questions not in (1, 2):
        raise ValueError("max_questions must be 1 or 2")
    scores = score["question_scores"]
    if not scores:
        return None
    best = max(scores, key=lambda q: q["net_gain"])
    selected = {
        "issues": [best["issue"]],
        "net_gain": best["net_gain"],
        "expected_gain": best["expected_gain"],
        "cost": best["cost"],
    }
    mass, matrix = score["weights"], score["pair_distances"]
    treatments = {s: {t["issue"]: t for t in v["treatments"]} for s, v in views.items()}
    candidates = []
    for a, b in combinations(scores, 2) if max_questions == 2 else []:
        i, j = a["issue"], b["issue"]
        if catalog[i]["question"].strip() == catalog[j]["question"].strip():
            continue
        groups = {}
        for sid, weight in mass.items():
            key = (treatments[sid][i]["answer"], treatments[sid][j]["answer"])
            groups.setdefault(key, {})[sid] = weight
        remaining = 0.0
        for group in groups.values():
            total = sum(group.values())
            if total:
                remaining += (
                    sum(
                        wi * wj * matrix[si][sj]
                        for si, wi in group.items()
                        for sj, wj in group.items()
                    )
                    / total
                )
        joint_gain = max(0.0, score["prior_dispersion"] - remaining)
        p, q = a["rho"], b["rho"]
        lo, hi = max(0.0, p + q - 1.0), min(p, q)

        def expected(c):
            return (p - c) * a["clear_gain"] + (q - c) * b["clear_gain"] + c * joint_gain

        both = min((lo, hi), key=expected)
        gain = expected(both)
        item = {
            "issues": [i, j],
            "expected_gain": gain,
            "cost": a["cost"] + b["cost"],
            "net_gain": gain - a["cost"] - b["cost"],
            "remaining_if_both_clear": remaining,
            "both_clear_probability_bounds": [lo, hi],
            "worst_case_clarity_probabilities": {
                "neither": max(0.0, 1 - p - q + both),
                "first_only": p - both,
                "second_only": q - both,
                "both": both,
            },
            "assumption": "fixed particle partitions and state-independent marginal clarity; worst case over joint clarity probabilities; per-question costs add",
        }
        candidates.append(item)
        if item["net_gain"] > selected["net_gain"] + 1e-9:
            selected = item
    selected = dict(selected, candidates=candidates)
    selected["action"] = "ask" if selected["net_gain"] > 0 else "research"
    indices = selected["issues"]
    texts = [catalog[k]["question"] for k in indices]
    selected["question"] = (
        texts[0]
        if len(texts) == 1
        else (
            "想确认两个使用条件：\n"
            + "\n".join(f"{n + 1}. {t}" for n, t in enumerate(texts))
            + "\n可以逐项回答，不确定的部分可以暂时跳过。"
        )
    )
    selected["axis_ids"] = list(
        dict.fromkeys(
            axis for k in indices for axis in catalog[k].get("axis_ids", [catalog[k]["axis_id"]])
        )
    )
    selected["answers"] = {
        sid: "\n".join(catalog[k]["answers"][treatments[sid][k]["answer"]] for k in indices)
        for sid in views
    }
    return selected

"""Exact gates only: no distance threshold, no inferred semantic equivalence."""

import json
from copy import deepcopy


def deduplicate_samples(samples):
    unique = {}
    assignments = {}
    for sample in samples:
        key = json.dumps(sample.preferences, sort_keys=True, ensure_ascii=False)
        if key in unique:
            unique[key].weight += sample.weight
        else:
            unique[key] = deepcopy(sample)
        assignments[sample.id] = unique[key].id
    return list(unique.values()), assignments


def no_question_score(reason, assignments):
    return {
        "action": "research",
        "selected_issue": None,
        "prior_dispersion": None,
        "question_scores": [],
        "reason": reason,
        "exact_gate": reason,
        "sample_assignments": assignments,
        "catalog": [],
        "views": {},
        "scope": "retained sampled states only; not proof of global preference certainty",
    }


def concentrated_support(values, weights, threshold):
    """Bound discarded mass, not semantic distance; no belief mutation."""
    import math

    if not values or len(values) != len(weights):
        return None
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("invalid gate weights")
    groups = {}
    for value, weight in zip(values, weights):
        key = json.dumps(value, sort_keys=True, ensure_ascii=False)
        groups[key] = groups.get(key, 0) + weight
    residual = max(0.0, 1 - max(groups.values()) / sum(weights))
    if 0 < residual <= threshold:
        return {
            "minority_mass": residual,
            "threshold": threshold,
            "policy": "dominant exact signature mass; approximation, not semantic equivalence",
        }
    return None


def approximate_skip(reason, audit):
    score = no_question_score(reason, {})
    score.pop("exact_gate")
    score.update(
        approximate_gate=audit,
        ask_evaluated=False,
        reason=reason,
        scope="approximate skip; not a quiet convergence observation",
    )
    return score

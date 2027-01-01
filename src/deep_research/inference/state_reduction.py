"""Small-support deterministic approximation for graph evaluation, not belief rewriting."""

from itertools import combinations
from copy import deepcopy


def reduce_states(samples, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError("positive state budget required")
    if len(samples) <= budget:
        return deepcopy(samples), {"before": len(samples), "after": len(samples), "lost_values": []}
    if len(samples) > 12:
        raise ValueError("exhaustive reduction supports at most 12 states")
    axes = list(samples[0].preferences)
    if any(set(s.preferences) != set(axes) for s in samples):
        raise ValueError("inconsistent state axes")
    pairs = {(k, v) for s in samples for k, v in s.preferences.items()}

    def distance(a, b):
        return sum(a.preferences[k] != b.preferences[k] for k in axes) / max(1, len(axes))

    def assess(indices):
        covered = {(k, v) for i in indices for k, v in samples[i].preferences.items()}
        assignment = [min(indices, key=lambda i: (distance(s, samples[i]), i)) for s in samples]
        loss = sum(s.weight * distance(s, samples[i]) for s, i in zip(samples, assignment))
        return (len(pairs - covered), loss, indices), assignment, pairs - covered

    key, assignment, lost = min(
        (assess(c) for c in combinations(range(len(samples)), budget)), key=lambda x: x[0]
    )
    chosen = key[2]
    result = [deepcopy(samples[i]) for i in chosen]
    for s in result:
        s.weight = 0.0
    by_id = {i: s for i, s in zip(chosen, result)}
    for s, i in zip(samples, assignment):
        by_id[i].weight += s.weight
    return result, {
        "before": len(samples),
        "after": len(result),
        "weighted_hamming_loss": key[1],
        "lost_values": [{"axis": k, "value": v} for k, v in sorted(lost)],
        "assignment": {s.id: samples[i].id for s, i in zip(samples, assignment)},
        "policy": "minimize lost per-axis named values, then weighted Hamming distance; aggregate weights; approximation, not equivalence",
    }

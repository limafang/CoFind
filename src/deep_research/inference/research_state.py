"""Interactive E-step value measured on conditional M-side research states.

The three equally weighted channels are a declared initial proxy, not calibrated utility.
Keep the old structural assessment for projection aggregation and record its gate in shadow.
"""

from collections import defaultdict
from .structural_em import StructuralInference, assess_structures, _normalised
from ..graph.base import StructureInduction

PURPOSES = ("conclusion", "clarify", "both", "background")
NEXT_ACTIONS = ("research", "explain", "ask", "hold")
CHANNELS = ("content", "purpose", "future")


def distances(induction, projection, ids):
    nodes = {c["id"] for c in projection.get("concepts", []) if c.get("parent_id") is not None}
    claims = set(induction.claims[ids[0]])
    for sid in ids:
        if set(induction.claims[sid]) != claims:
            raise ValueError("research states must cover the same claims")
        for field, allowed in (("purposes", PURPOSES), ("next_actions", NEXT_ACTIONS)):
            row = getattr(induction, field).get(sid, {})
            if set(row) != nodes or any(v not in allowed for v in row.values()):
                raise ValueError(f"{field} must cover every shared branch with a valid value")
    # Fixed input groups: adding many claims in one branch must not dominate the distance.
    owners = defaultdict(set)
    for link in projection.get("claim_links", []):
        if link["concept_id"] in nodes:
            owners[link["claim_id"]].add(link["concept_id"])
    groups = defaultdict(list)
    for cid in sorted(claims):
        groups[tuple(sorted(owners[cid])) or ("pending",)].append(cid)
    matrix = {}
    for i in ids:
        for j in ids:
            content = sum(
                sum(induction.claims[i][c] != induction.claims[j][c] for c in group) / len(group)
                for group in groups.values()
            ) / max(1, len(groups))
            purpose = sum(
                induction.purposes[i][n] != induction.purposes[j][n] for n in nodes
            ) / max(1, len(nodes))
            future = sum(
                induction.next_actions[i][n] != induction.next_actions[j][n] for n in nodes
            ) / max(1, len(nodes))
            matrix[i, j] = dict(content=content, purpose=purpose, future=future)
    return matrix


def dispersion(matrix, mass):
    total = sum(mass.values())
    if total <= 0:
        return dict.fromkeys(CHANNELS, 0.0)
    return {
        c: sum(wi * wj * matrix[i, j][c] for i, wi in mass.items() for j, wj in mass.items())
        / total**2
        for c in CHANNELS
    }


def mean(channels):
    return sum(channels.values()) / len(CHANNELS)


class ResearchStateInference(StructuralInference):
    research_state = True

    def assess_structures(
        self, belief, induction, projection, research_value=0.05, *, samples=None
    ):
        samples = belief.expectation_samples() if samples is None else samples
        result = assess_structures(belief, induction, projection, research_value, samples=samples)
        legacy = {
            "disagreement": result.disagreement,
            "ask_value": result.ask_value,
            "action": result.action,
            "question_scores": result.question_scores,
        }
        ids = [s.id for s in samples]
        matrix = distances(induction, projection, ids)
        mass = dict(zip(ids, _normalised(samples)))
        prior = dispersion(matrix, mass)
        axes = {axis.id: axis for axis in belief.axes}
        scores, best, best_value = [], None, float("-inf")
        for q in induction.questions:
            posterior = dict.fromkeys(CHANNELS, 0.0)
            outcomes = []
            rho = axes[q.axis_id].rho
            for label in sorted(set(q.answers.values())):
                group = {sid: w for sid, w in mass.items() if q.answers[sid] == label}
                probability = sum(group.values())
                if probability <= 0:
                    continue
                remaining = dispersion(matrix, group)
                for c in CHANNELS:
                    posterior[c] += probability * remaining[c]
                outcomes.append(
                    {
                        "answer": label,
                        "probability_given_clear": probability,
                        "probability": rho * probability,
                        "channels": remaining,
                        "sample_weights": {sid: w / probability for sid, w in group.items()},
                    }
                )
            gain_channels = {c: prior[c] - posterior[c] for c in CHANNELS}
            # Weighted categorical mismatch is a Gini impurity; partitions cannot increase
            # its expected value. Do not hide substantive negative gains behind a clamp.
            if min(gain_channels.values()) < -1e-9:
                raise ValueError("answer partition increased expected research-state dispersion")
            clear_gain = max(0.0, mean(gain_channels))
            expected_gain = rho * clear_gain  # unclear answer retains the prior, counted once
            value = expected_gain - q.cost
            score = {
                "axis_id": q.axis_id,
                "text": q.text,
                "rho": rho,
                "cost": q.cost,
                "disagreement_gain": clear_gain,
                "gain_by_channel": gain_channels,
                "expected_posterior_disagreement": mean(posterior),
                "expected_remaining_with_unclear": mean(prior) - expected_gain,
                "expected_gain": expected_gain,
                "ask_value": value,
                "outcomes": outcomes,
                "unclear_probability": 1 - rho,
                "would_ask_at_legacy_threshold": value > max(0, research_value),
            }
            scores.append(score)
            if value > best_value:
                best, best_value = q, value
        result.disagreement = mean(prior)
        result.question = best
        result.ask_value = best_value if best else 0.0
        result.question_scores = scores
        result.action = "ask" if best and best_value > 0 else "research"
        branch_states = {}
        for n in (
            c["id"] for c in projection.get("concepts", []) if c.get("parent_id") is not None
        ):
            branch_states[n] = {}
            for field in ("purposes", "next_actions"):
                votes = defaultdict(float)
                for sid, weight in mass.items():
                    votes[getattr(induction, field)[sid][n]] += weight
                branch_states[n][field] = dict(votes)
        noise = dict.fromkeys(CHANNELS, 0.0)
        pairs = 0
        for draws in induction.research_state_draws.values():
            for i in range(len(draws)):
                for j in range(i + 1, len(draws)):
                    pair = [draws[i], draws[j]]
                    check = StructureInduction(
                        claims={str(k): d["mapping"] for k, d in enumerate(pair)},
                        purposes={str(k): d["purposes"] for k, d in enumerate(pair)},
                        next_actions={str(k): d["next_actions"] for k, d in enumerate(pair)},
                    )
                    delta = distances(check, projection, ["0", "1"])["0", "1"]
                    for c in CHANNELS:
                        noise[c] += delta[c]
                    pairs += 1
        noise = {c: v / pairs for c, v in noise.items()} if pairs else None
        result.research_state = {
            "version": "research-state.v1",
            "prior_channels": prior,
            "channel_weights": dict.fromkeys(CHANNELS, 1 / 3),
            "net_gain_threshold": 0.0,
            "unclear_answer_assumption": "no update",
            "legacy_shadow": legacy,
            "views": {
                sid: {
                    "mapping": induction.claims[sid],
                    "purposes": induction.purposes[sid],
                    "next_actions": induction.next_actions[sid],
                }
                for sid in ids
            },
            "branch_states": branch_states,
            "repeat_noise": {
                "pairs": pairs,
                "mean_pair_distance_by_channel": noise,
                "used_to_adjust_gate": False,
            },
            "draws": induction.research_state_draws,
            "sampling": "balanced_gaussian_strata"
            if hasattr(belief, "covariance")
            else "supplied_particles",
        }
        return result

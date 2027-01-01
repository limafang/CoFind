"""Structural E step: dispersion is measured on induced argument structures, not on a
four-symbol action alphabet.

The shipped statistic was `1 - max(mass over {assign, propose, background, pending})`. Measured
result: every claim received the same symbol for all 32 posterior samples, so dispersion was
identically zero and the ask gate could never fire. The symbol carrier was the problem: it
collapses "this claim belongs to the Europe branch" and "this claim belongs to the Asia branch"
into the same observation.

Here the posterior is probed in the space that actually varies with the user: which branch each
claim serves, and which branches are still needed at all. The question-selection arithmetic is
unchanged, and questions are still scored on the same samples, so nothing is added outside the
E-step posterior.
"""

from __future__ import annotations

from collections import defaultdict

from ..graph.structure import DEFAULT_WEIGHTS, build, weighted_dispersion
from ..utils.numbers import probability
from .types import Assessment


def _normalised(samples):
    total = sum(probability(s.weight) for s in samples)
    if total <= 0:
        raise ValueError("E-step samples carry no posterior mass")
    return [probability(s.weight) / total for s in samples]


def assess_structures(
    belief,
    induction,
    projection,
    research_value=0.05,
    *,
    samples=None,
    weights=None,
    _decision_rule=None,
):
    """Score structural dispersion under the posterior and the expected value of asking."""
    from .coupled_em import choose_action  # shared decision rule

    belief.validate()
    probability(research_value)
    samples = belief.expectation_samples() if samples is None else samples
    ids = [s.id for s in samples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("E-step samples require unique IDs")

    missing = [i for i in ids if i not in induction.claims]
    if missing:
        raise ValueError(f"induction is missing samples: {missing[:5]}")
    graphs = {i: build(projection, induction.claims[i], induction.roles.get(i)) for i in ids}
    mass = dict(zip(ids, _normalised(samples)))

    def weighted(sample_ids):
        picked = [graphs[i] for i in sample_ids]
        return weighted_dispersion(picked, [mass[i] for i in sample_ids], weights)

    prior = weighted(ids)

    axes = {a.id: a for a in belief.axes}
    best, best_value, question_scores = None, float("-inf"), []
    for q in induction.questions:
        probability(q.cost)
        if q.axis_id not in axes or set(q.answers) != set(ids) or not q.text.strip():
            raise ValueError("invalid question or answer partition")
        if any(not isinstance(v, str) or not v.strip() for v in q.answers.values()):
            raise ValueError("question answers must be non-empty labels")
        posterior = 0.0
        for label in set(q.answers.values()):
            group = [i for i in ids if q.answers[i] == label]
            if group:
                posterior += sum(mass[i] for i in group) * weighted(group)
        gain = max(0.0, prior - posterior)
        value = axes[q.axis_id].rho * gain - q.cost
        question_scores.append(
            {
                "axis_id": q.axis_id,
                "text": q.text,
                "rho": axes[q.axis_id].rho,
                "expected_posterior_disagreement": posterior,
                "disagreement_gain": gain,
                "cost": q.cost,
                "ask_value": value,
            }
        )
        if value > best_value:
            best, best_value = q, value
    if best is None:
        best_value = 0.0

    responsibilities = defaultdict(dict)
    for i in ids:
        for claim, concept in induction.claims[i].items():
            if concept != "background":
                responsibilities[claim][concept] = (
                    responsibilities[claim].get(concept, 0.0) + mass[i]
                )

    # Branch-level summary, in words the projector and the researcher can actually read.
    branch_support, role_mass = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for i in ids:
        for concept in induction.claims[i].values():
            if concept != "background":
                branch_support[concept] += mass[i]
        for concept, role in (induction.roles.get(i) or {}).items():
            role_mass[concept][role] += mass[i]

    result = Assessment(
        prior,
        best,
        best_value,
        research_value,
        "research",
        {c: dict(v) for c, v in responsibilities.items()},
        samples,
        induction.claims,
        question_scores,
    )
    result.induction = induction
    label_mass = defaultdict(lambda: defaultdict(float))
    for i in ids:
        for concept, label in (induction.labels.get(i) or {}).items():
            label_mass[concept][label] += mass[i]
    titles = {c["id"]: c.get("title", c["id"]) for c in projection.get("concepts", [])}
    result_labels = {c: max(sorted(v), key=lambda k: v[k]) for c, v in label_mass.items()}
    result.branch_titles = titles
    result.branch_labels = result_labels
    result.branch_support = dict(branch_support)
    result.branch_roles = {c: max(sorted(r), key=lambda k: r[k]) for c, r in role_mass.items()}
    result.action = (_decision_rule or choose_action)(result)
    return result


class StructuralInference:
    """Structural dispersion with the shipped decision rule.

    `assess()` is kept so this still satisfies the legacy inference contract; the shipped
    four-symbol path is available unchanged for comparison and for old fixtures.
    """

    def __init__(self, weights=None, link_threshold: float = 0.5):
        if not 0 <= link_threshold < 1:
            raise ValueError("link_threshold must be in [0, 1)")
        self.weights = weights
        self.link_threshold = link_threshold

    def assess(self, belief, votes, questions, research_value=0.05, *, samples=None):
        from .coupled_em import assess as legacy

        return legacy(
            belief, votes, questions, research_value, samples=samples, _decision_rule=self.decide
        )

    def assess_structures(
        self, belief, induction, projection, research_value=0.05, *, samples=None
    ):
        return assess_structures(
            belief,
            induction,
            projection,
            research_value,
            samples=samples,
            weights=self.weights,
            _decision_rule=self.decide,
        )

    def decide(self, assessment):
        from .coupled_em import choose_action

        return choose_action(assessment)

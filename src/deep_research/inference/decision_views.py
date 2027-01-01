"""Experimental Ask proxy over decisions expressed by freely organized concept graphs.

No claim ownership or graph edit distance. Equal-weight categorical mismatch across
material roles and concrete exploration choices; answer labels only partition mass.
This module does not replace the production stopping or projection mechanism.
"""

import math

ROLES = ("core", "condition", "explain", "exclude", "background")


def validate_catalog(catalog, axis_ids, *, max_answers=4):
    issues = catalog.get("issues", [])
    if not 1 <= len(issues) <= 4:
        raise ValueError("expected 1–4 decision issues")
    for item in issues:
        if item.get("axis_id") not in axis_ids:
            raise ValueError("unknown preference axis")
        related = item.get("axis_ids", [item["axis_id"]])
        if (
            not isinstance(related, list)
            or not related
            or any(not isinstance(x, str) for x in related)
            or len(set(related)) != len(related)
            or item["axis_id"] not in related
            or not set(related) <= set(axis_ids)
        ):
            raise ValueError("invalid related axes")
        for key in ("topic", "question"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"missing {key}")
        for key in ("answers", "future_options"):
            options = item.get(key, [])
            limit = max_answers if key == "answers" else 4
            if (
                len(options) < 2
                or (limit is not None and len(options) > limit)
                or len(set(options)) != len(options)
                or any(not isinstance(x, str) or not x.strip() for x in options)
            ):
                raise ValueError(f"{key} needs distinct short labels within its configured limit")
    return issues


def position(value, count):
    return type(value) is int and 0 <= value < count


def validate_view(view, issues, *, max_concepts=12, require_single_root=False):
    """Validate an acyclic concept forest; projections may require a single root."""
    nodes = view.get("concepts", [])
    if not nodes or (max_concepts is not None and len(nodes) > max_concepts):
        raise ValueError(f"expected a nonempty graph with at most {max_concepts} concepts")
    roots = []
    for i, node in enumerate(nodes):
        if not isinstance(node.get("title"), str) or not node["title"].strip():
            raise ValueError("concept needs title")
        parent = node.get("parent")
        if parent is None:
            roots.append(i)
        elif not position(parent, len(nodes)):
            raise ValueError("invalid concept parent")
        seen = {i}
        while parent is not None:
            if not position(parent, len(nodes)) or parent in seen:
                raise ValueError("invalid concept tree or cycle")
            seen.add(parent)
            parent = nodes[parent].get("parent")
    if require_single_root and len(roots) != 1:
        raise ValueError("expected one root")
    rows = view.get("treatments", [])
    if len(rows) != len(issues) or {r.get("issue") for r in rows} != set(range(len(issues))):
        raise ValueError("treatments must cover each issue once")
    for row in rows:
        issue = issues[row["issue"]]
        if row.get("role") not in ROLES or not position(
            row.get("future"), len(issue["future_options"])
        ):
            raise ValueError("invalid treatment")
        if not position(row.get("answer"), len(issue["answers"])):
            raise ValueError("invalid hypothetical answer")
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("treatment needs brief justification")
    return view


def score_views(
    views,
    weights,
    issues,
    rhos,
    cost=0.02,
    *,
    max_concepts=12,
    distance_matrix=None,
    question_costs=None,
    uninformative_answers=None,
):
    if not views or set(views) != set(weights):
        raise ValueError("views and weights must cover identical samples")
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("invalid ask cost")
    if question_costs is not None and (
        len(question_costs) != len(issues)
        or any(
            not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(c) or c < 0
            for c in question_costs
        )
    ):
        raise ValueError("invalid per-question costs")
    for value in weights.values():
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid sample mass")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("zero sample mass")
    mass = {k: v / total for k, v in weights.items()}
    treatments = {}
    for sid, view in views.items():
        validate_view(view, issues, max_concepts=max_concepts)
        treatments[sid] = {r["issue"]: r for r in view["treatments"]}
    matrix = {
        i: {
            j: sum(
                treatments[i][k][field] != treatments[j][k][field]
                for k in range(len(issues))
                for field in ("role", "future")
            )
            / (2 * len(issues))
            for j in views
        }
        for i in views
    }
    if distance_matrix is not None:
        if set(distance_matrix) != set(views) or any(
            set(row) != set(views) for row in distance_matrix.values()
        ):
            raise ValueError("fixed distance must cover the same samples")
        for i in views:
            for j in views:
                value = distance_matrix[i][j]
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    or value != distance_matrix[j][i]
                    or (i == j and value != 0)
                ):
                    raise ValueError("invalid fixed distance")
        matrix = distance_matrix

    def dispersion(group):
        z = sum(group.values())
        return (
            sum(wi * wj * matrix[i][j] for i, wi in group.items() for j, wj in group.items()) / z**2
            if z
            else 0.0
        )

    prior = dispersion(mass)
    scores = []
    for k, issue in enumerate(issues):
        related = issue.get("axis_ids", [issue["axis_id"]])
        if any(not math.isfinite(rhos[axis]) or not 0 <= rhos[axis] <= 1 for axis in related):
            raise ValueError("invalid rho")
        rho = rhos[issue["axis_id"]]
        issue_cost = cost if question_costs is None else question_costs[k]
        if not math.isfinite(rho) or not 0 <= rho <= 1:
            raise ValueError("invalid rho")
        outcomes = []
        for answer, label in enumerate(issue["answers"]):
            group = {s: w for s, w in mass.items() if treatments[s][k]["answer"] == answer}
            probability = sum(group.values())
            if not probability:
                continue
            uninformative = answer in (uninformative_answers or {}).get(k, ())
            posterior = mass if uninformative else group
            outcomes.append(
                {
                    "answer": label,
                    "probability_given_clear": probability,
                    "probability": rho * probability,
                    "dispersion": dispersion(posterior),
                    "posterior_weights": {
                        s: w / sum(posterior.values()) for s, w in posterior.items()
                    },
                    **({"informative": False} if uninformative else {}),
                }
            )
        remaining = sum(o["probability_given_clear"] * o["dispersion"] for o in outcomes)
        gain = prior - remaining
        if gain < -1e-9 and not (uninformative_answers or {}).get(k):
            raise ValueError("categorical partition increased expected dispersion")
        gain = max(0.0, gain)
        scores.append(
            {
                "issue": k,
                "question": issue["question"],
                "rho": rho,
                "prior_dispersion": prior,
                "remaining_if_clear": remaining,
                "clear_gain": gain,
                "expected_gain": rho * gain,
                "remaining_with_unclear": prior - rho * gain,
                "cost": issue_cost,
                "net_gain": rho * gain - issue_cost,
                "outcomes": outcomes,
                "unclear_probability": 1 - rho,
            }
        )
    best = max(scores, key=lambda s: s["net_gain"])
    return {
        "version": "free-concept-decisions.v1",
        "prior_dispersion": prior,
        "pair_distances": matrix,
        "weights": mass,
        "question_scores": scores,
        "selected_issue": best["issue"],
        "action": "ask" if best["net_gain"] > 0 else "research",
        "assumptions": [
            (
                "fixed candidate-independent decision distance"
                if distance_matrix is not None
                else "equal weight for every issue and its role/future fields"
            ),
            "rho approximates effective answer probability; unclear leaves belief unchanged",
            "deterministic hypothetical answers partition current particles",
            "decision proxy, not full graph distance or proof of joint convergence",
        ],
    }

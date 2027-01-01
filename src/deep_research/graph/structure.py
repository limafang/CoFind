"""Induced argument structures, the distance between them, and their aggregation (the M step).

The E-step observable is no longer a four-symbol verb per (claim, sample). It is, for each
sample, a *structure*: which concept each claim belongs to, plus the role each concept plays
for that user. Both channels are needed:

  claim channel   a claim moving to a different concept, or to "background"
  concept channel a whole branch losing all support (it disappears), or changing role

A branch disappearing is how a relevance change shows up: if a user rules out a region, every
claim under that region becomes irrelevant and the branch empties. Aggregate over samples and
the branch is dropped from the view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BACKGROUND = "background"
ROLES = ("primary", "supporting", "not_needed")

DEFAULT_WEIGHTS = {"claim": 0.55, "concept": 0.35, "role": 0.10}


@dataclass(frozen=True)
class StructureGraph:
    """One sample's induced structure over a fixed concept set."""

    links: frozenset  # {(claim_id, concept_id)}
    active: frozenset  # concept ids carrying at least one claim
    roles: dict = field(default_factory=dict)  # concept_id -> primary|supporting|not_needed
    parents: dict = field(default_factory=dict)  # concept_id -> parent_id


def concept_ids(projection: dict) -> list[str]:
    return [c["id"] for c in projection.get("concepts", []) if c.get("parent_id") is not None]


def build(projection: dict, assignment: dict, roles: dict | None = None) -> StructureGraph:
    """Turn one sample's {claim_id: concept_id|'background'} into a structural view."""
    known = set(concept_ids(projection))
    links = {(claim, target) for claim, target in assignment.items() if target in known}
    unknown = {c: t for c, t in assignment.items() if t != BACKGROUND and t not in known}
    if unknown:
        raise ValueError(f"assignment names unknown concepts: {sorted(set(unknown.values()))}")
    parents = {c["id"]: c.get("parent_id") for c in projection.get("concepts", [])}
    clean_roles = {c: r for c, r in (roles or {}).items() if c in known and r in ROLES}
    return StructureGraph(frozenset(links), frozenset(c for _, c in links), clean_roles, parents)


def _jaccard(a, b) -> float:
    union = set(a) | set(b)
    return len(set(a) & set(b)) / len(union) if union else 1.0


def structural_distance(a: StructureGraph, b: StructureGraph, weights: dict | None = None) -> dict:
    """Channel-wise distance in [0, 1] plus the weighted total."""
    w = weights or DEFAULT_WEIGHTS
    claim = 1 - _jaccard(a.links, b.links)
    concept = 1 - _jaccard(a.active, b.active)
    shared = set(a.roles) | set(b.roles)
    if shared:
        disagreements = sum(1 for c in shared if a.roles.get(c) != b.roles.get(c))
        role = disagreements / len(shared)
    else:
        role = 0.0
    total = w["claim"] * claim + w["concept"] * concept + w["role"] * role
    return {"total": total, "claim": claim, "concept": concept, "role": role}


def dispersion(graphs: list[StructureGraph], weights: dict | None = None) -> float:
    """Mean pairwise structural distance; with two equal-weight samples this matches
    the shipped `1 - max(mass)` scale."""
    if len(graphs) < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(len(graphs)):
        for j in range(i + 1, len(graphs)):
            total += structural_distance(graphs[i], graphs[j], weights)["total"]
            count += 1
    return total / count if count else 0.0


def weighted_dispersion(
    graphs: list[StructureGraph], weights: list[float], metric: dict | None = None
) -> float:
    """Probability-weighted expected pairwise distance: sum_ij w_i w_j d(G_i, G_j).

    Low-probability but decisive intents enter with their true (small) weight instead of
    being either missed by unweighted Monte Carlo or over-weighted by hand-picked extremes.
    """
    total_mass = sum(weights)
    if len(graphs) < 2 or total_mass <= 0:
        return 0.0
    acc, mass = 0.0, 0.0
    for i in range(len(graphs)):
        for j in range(i + 1, len(graphs)):
            pair = weights[i] * weights[j]
            acc += pair * structural_distance(graphs[i], graphs[j], metric)["total"]
            mass += pair
    return acc / mass if mass else 0.0


@dataclass
class AggregatedStructure:
    links: set
    active: set
    roles: dict
    support: dict = field(default_factory=dict)  # (claim, concept) -> expected mass
    concept_mass: dict = field(default_factory=dict)  # concept -> expected link mass


def drop_claims(graph: StructureGraph, claim_ids) -> StructureGraph:
    """The same structure with those claims' links removed.

    This is the marginal-effect probe behind the joint stopping rule: aggregate with and
    without the claims a round just produced, and the difference is exactly what that round's
    material did to the view. It costs no model call, because the per-sample structures are
    already in hand.
    """
    links = frozenset((claim, concept) for claim, concept in graph.links if claim not in claim_ids)
    return StructureGraph(
        links, frozenset(concept for _, concept in links), graph.roles, graph.parents
    )


def skeleton(aggregated: AggregatedStructure, branches=None) -> tuple:
    """The view's *shape*: which branches exist and how they rank.

    Deliberately excludes how much support each branch has, so that a round which only piles
    more material onto an unchanged argument does not read as a narrative change. Excluding it
    is also what removes the need for a calibrated threshold: the result is discrete.

    `branches` restricts the comparison to real branches. The aggregate's `active` set also
    carries the container ancestors a tree needs (including the root), which are not branches
    and would only add noise to a round-over-round trace.
    """
    active = aggregated.active if branches is None else aggregated.active & branches
    ranked = sorted(
        active, key=lambda concept: (-aggregated.concept_mass.get(concept, 0.0), concept)
    )
    return frozenset(active), tuple(ranked)


def aggregate(
    graphs: list[StructureGraph],
    weights: list[float],
    *,
    link_threshold: float = 0.5,
    concept_threshold: float = 0.5,
    role_threshold: float = 0.5,
) -> AggregatedStructure:
    """The M step: vote the per-sample structures into one view.

    Two survival rules, because the claim channel and the concept channel are different objects:

    * a **branch** survives when the expected number of claims filed under it exceeds
      ``concept_threshold``. A branch that a majority of intents still use survives even when
      they use it for *different* claims — otherwise per-link voting would silently delete
      branches that are individually well supported.
    * a **claim link** survives when more than ``link_threshold`` of the posterior mass puts
      that claim there.
    """
    total_mass = sum(weights)
    if total_mass <= 0:
        raise ValueError("aggregation needs positive posterior mass")
    support: dict[tuple[str, str], float] = {}
    role_mass: dict[tuple[str, str], float] = {}
    concept_mass: dict[str, float] = {}
    for graph, weight in zip(graphs, weights):
        share = weight / total_mass
        for link in graph.links:
            support[link] = support.get(link, 0.0) + share
            concept_mass[link[1]] = concept_mass.get(link[1], 0.0) + share
        for concept, role in graph.roles.items():
            role_mass[(concept, role)] = role_mass.get((concept, role), 0.0) + share
            concept_mass.setdefault(concept, 0.0)
    active = {c for c, mass in concept_mass.items() if mass > concept_threshold}
    # A container branch must survive whenever any of its descendants does: the model files
    # claims under the specific child, so a parent would otherwise be dropped while its own
    # children remain, which is not a valid tree.
    parents = graphs[0].parents if graphs else {}
    for concept in list(active):
        cursor = parents.get(concept)
        while cursor is not None and cursor not in active:
            active.add(cursor)
            cursor = parents.get(cursor)
    links = {link for link, mass in support.items() if mass > link_threshold and link[1] in active}
    roles: dict[str, str] = {}
    for concept in {c for c, _ in role_mass}:
        best = max(ROLES, key=lambda r: role_mass.get((concept, r), 0.0))
        if role_mass.get((concept, best), 0.0) > role_threshold:
            roles[concept] = best
    return AggregatedStructure(links, active, roles, support, concept_mass)


def apply_to_projection(
    projection: dict, aggregated: AggregatedStructure, claim_ids: set[str]
) -> dict:
    """Rebuild a projection dict from an aggregated structure, keeping titles and hierarchy.

    Branches that lost support are dropped. A surviving branch whose ancestors were dropped is
    re-parented to the nearest surviving ancestor, or to the root. Takeaways are cleared on the
    surviving branches: after reorganisation they would describe a subtree that no longer exists.
    """
    concepts = {c["id"]: dict(c) for c in projection.get("concepts", [])}
    root = projection.get("root_concept_id")
    if root not in concepts:
        raise ValueError("projection has no usable root")
    kept = set(aggregated.active) | {root}
    parents = {cid: c.get("parent_id") for cid, c in concepts.items()}

    def nearest_kept_parent(cid):
        cursor = parents.get(cid)
        seen = set()
        while cursor is not None and cursor not in seen:
            if cursor in kept:
                return cursor
            seen.add(cursor)
            cursor = parents.get(cursor)
        return root

    ordered = [concepts[root]]
    ordered.extend(concepts[cid] for cid in concepts if cid != root and cid in kept)
    rebuilt = []
    for concept in ordered:
        item = dict(concept)
        if item["id"] != root:
            item["parent_id"] = nearest_kept_parent(item["id"])
        item["takeaway"] = ""  # stale after reorganisation
        rebuilt.append(item)

    links = [
        {"concept_id": concept, "claim_id": claim, "role": "supports"}
        for claim, concept in sorted(aggregated.links)
    ]
    assigned = {l["claim_id"] for l in links}
    pending = sorted(claim_ids - assigned)
    return {
        "root_concept_id": root,
        "concepts": rebuilt,
        "claim_links": links,
        "pending": pending,
        "user_context": projection.get("user_context", ""),
        "mode": "argument",
    }


def weighted_graphs(induction, projection: dict, samples):
    """Per-sample induced structures paired with their posterior masses."""
    pairs = [
        (build(projection, induction.claims[s.id], induction.roles.get(s.id)), float(s.weight))
        for s in samples
        if s.id in induction.claims
    ]
    if not pairs:
        raise ValueError("induction carries no usable samples")
    return [graph for graph, _ in pairs], [weight for _, weight in pairs]


def aggregate_induction(
    induction, projection: dict, samples, *, link_threshold: float = 0.5, metric: dict | None = None
):
    """Build one view from an induction, weighting each sample by its posterior mass."""
    graphs, weights = weighted_graphs(induction, projection, samples)
    return aggregate(graphs, weights, link_threshold=link_threshold)


def narrative_effect(
    induction, projection: dict, samples, new_claim_ids, *, link_threshold: float = 0.5
):
    """What did this round's new material do to the view's shape?

    Returns ``(view, view_without_this_round, moved, detail)``. ``moved`` is the first half of
    the joint stopping rule -- "本轮不会产出任何再影响现有叙事的材料" -- and it is user-relative
    by construction, because the same claims are aggregated under the current posterior.

    Roles are not part of the comparison: the induction assigns them per sample independently of
    which claims exist, so removing links cannot move them and a marginal test could not see it.
    Role changes are observed round-over-round instead (see `inference.convergence`).
    """
    graphs, weights = weighted_graphs(induction, projection, samples)
    view = aggregate(graphs, weights, link_threshold=link_threshold)
    if not new_claim_ids:
        return (
            view,
            view,
            False,
            {"new_claims": 0, "entered": [], "left": [], "rank_changed": False},
        )
    without = aggregate(
        [drop_claims(graph, new_claim_ids) for graph in graphs],
        weights,
        link_threshold=link_threshold,
    )
    branches = set(concept_ids(projection))
    after_active, after_rank = skeleton(view, branches)
    before_active, before_rank = skeleton(without, branches)
    entered = sorted(after_active - before_active)
    left = sorted(before_active - after_active)
    rank_changed = after_rank != before_rank
    detail = {
        "new_claims": len(new_claim_ids),
        "entered": entered,
        "left": left,
        "rank_changed": rank_changed,
        "branches_without": sorted(before_active),
        "branches_with": sorted(after_active),
        "rank_without": list(before_rank),
        "rank_with": list(after_rank),
    }
    return view, without, bool(entered or left or rank_changed), detail


def graphs_for(induction, projection: dict, samples):
    return [
        build(projection, induction.claims[s.id], induction.roles.get(s.id))
        for s in samples
        if s.id in induction.claims
    ]


_LEADING = (
    "梳理",
    "比较",
    "对比",
    "评估",
    "确定",
    "给出",
    "提炼",
    "分析",
    "调研",
    "整理",
    "了解",
    "明确",
)
_CUTS = ("（", "(", "：", ":", "，", ",", "、", "—", " - ", "；", ";")


def short_label(title: str, limit: int = 12) -> str:
    """A compact label for a branch, so research instructions can be acted on precisely.

    A wall of full titles ("梳理北美（美国、加拿大）AI/NLP 博士项目的研究实力…") cannot be
    followed ("stop searching X"), so branch references are compressed to a few characters.
    The model is asked for a label first; this is the deterministic fallback.
    """
    text = str(title).strip()
    for prefix in _LEADING:
        if text.startswith(prefix):
            text = text[len(prefix) :].lstrip("与和的")
            break
    cut = min((text.index(mark) for mark in _CUTS if mark in text), default=len(text))
    text = text[:cut].strip()
    if len(text) < 2:
        text = str(title).strip()
    return text[:limit]

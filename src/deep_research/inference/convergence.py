"""The joint stopping rule: one round, three terms, no calibrated threshold.

Convergence is a single joint statement rather than two independently testable counters:

    本轮既不产出再影响现有叙事的材料   (narrative)
    也不改变系统对用户的估计           (estimate)
    也不产出用户需要知道的内容         (disclosure)

Each term needs the *other* side's state to be measured -- "does this material affect the
narrative" needs the current posterior, "does this material affect the user" needs the current
view -- so the coupling is inside the definition instead of being an extra mechanism. That is
why a one-sided rule fails in principle, not merely in tuning: stopping on the narrative term
alone stops during a `user` round, and stopping on the estimate alone stops during a `world`
round.

User convergence compares the posterior itself (means, covariance, particle mass and rho),
axis meaning, and received answers. Candidate question wording is acquisition-policy metadata,
not a user observation. An outstanding Ask blocks stopping through disclosure. Numerical
comparison only ignores floating-point roundoff (1e-9), not substantive posterior drift.
Rho-only changes for factors confirmed in both snapshots with unchanged values are
logged but do not block convergence; confirmation/reopening still counts as movement.
The world-side marginal narrative test remains coupled to the current posterior; this is an
operational stopping heuristic, not a theorem of global EM convergence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math

ROUND_QUADRANTS = ("converged", "user", "world", "coupled")
STOPPING_RULES = ("joint", "world", "user", "legacy")


@dataclass(frozen=True)
class RoundSignals:
    """What one round moved, in the terms the joint stopping rule reads."""

    round: int
    narrative: bool
    estimate: bool
    disclosure: bool
    narrative_detail: dict = field(default_factory=dict)
    estimate_detail: dict = field(default_factory=dict)
    disclosure_detail: dict = field(default_factory=dict)
    dispersion: float = 0.0

    @property
    def quiet(self) -> bool:
        """No side moved: this round is a joint fixed point."""
        return not (self.narrative or self.estimate or self.disclosure)

    @property
    def user_side(self) -> bool:
        return self.estimate or self.disclosure

    @property
    def quadrant(self) -> str:
        if self.quiet:
            return "converged"  # ① neither side moved
        if self.narrative and self.user_side:
            return "coupled"  # ④ both moving: the interference regime
        return "world" if self.narrative else "user"

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "narrative": self.narrative,
            "estimate": self.estimate,
            "disclosure": self.disclosure,
            "quadrant": self.quadrant,
            "quiet": self.quiet,
            "dispersion": self.dispersion,
            "narrative_detail": self.narrative_detail,
            "estimate_detail": self.estimate_detail,
            "disclosure_detail": self.disclosure_detail,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "RoundSignals":
        """Rebuild from a recorded round, so analysis can re-apply the stopping rules."""
        return cls(
            int(value["round"]),
            bool(value["narrative"]),
            bool(value["estimate"]),
            bool(value["disclosure"]),
            dict(value.get("narrative_detail") or {}),
            dict(value.get("estimate_detail") or {}),
            dict(value.get("disclosure_detail") or {}),
            float(value.get("dispersion") or 0.0),
        )


def _posterior(value):
    axes = [str(a["id"]) for a in value.get("axes", [])]
    if "mean" in value:
        return {
            "mean": dict(zip(axes, value["mean"])),
            "covariance": {a: dict(zip(axes, value["covariance"][i])) for i, a in enumerate(axes)},
        }
    mass = {}
    for particle in value.get("particles", []):
        key = json.dumps(particle["preferences"], sort_keys=True, ensure_ascii=False)
        mass[key] = mass.get(key, 0.0) + particle["weight"]
    return {"particle_mass": {k: v for k, v in mass.items() if v > 0}}


def _same(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
    return left == right


def snapshot(belief, assessment, factor_status=None) -> dict:
    """User posterior plus separate acquisition metadata, detached from mutable belief."""
    value = belief.to_dict()
    axes = list(value.get("axes") or [])
    observations = list(value.get("observations") or [])
    question = getattr(assessment, "question", None)
    factor_values = {}
    for axis in axes:
        key = str(axis["id"])
        if "particles" in value:
            mass = {}
            for particle in value["particles"]:
                option = json.dumps(
                    particle["preferences"][key], ensure_ascii=False, sort_keys=True
                )
                mass[option] = mass.get(option, 0.0) + particle["weight"]
            factor_values[key] = {option: weight for option, weight in mass.items() if weight > 0}
    # Copy state labels only: explanation wording is not a user-state transition.
    states = {str(key): row["state"] for key, row in (factor_status or {}).items()}
    return {
        "axes": tuple(sorted(str(axis.get("id")) for axis in axes)),
        "posterior": _posterior(value),
        "descriptions": {str(axis["id"]): axis.get("description", "") for axis in axes},
        "anchors": tuple(
            (str(axis.get("id")), str(axis.get("low")), str(axis.get("high"))) for axis in axes
        ),
        "rho": {str(axis.get("id")): axis.get("rho") for axis in axes},
        "factor_states": states,
        "factor_values": factor_values,
        "constraints": tuple(sorted(str(item) for item in (value.get("constraints") or []))),
        "question": getattr(question, "text", None),
        "action": getattr(assessment, "action", "research"),
        "roles": dict(getattr(assessment, "branch_roles", {}) or {}),
        "answers": sum(1 for item in observations if item.get("kind") == "answer"),
    }


def estimate_moved(previous: dict, current: dict) -> tuple[bool, dict]:
    """Compare belief state; record candidate-question changes without gating on them."""
    axes_changed = previous["axes"] != current["axes"]
    answered = current["answers"] > previous["answers"]
    gate_changed = (previous["question"], previous["action"]) != (
        current["question"],
        current["action"],
    )
    posterior_changed = not _same(previous.get("posterior"), current.get("posterior"))
    descriptions_changed = previous.get("descriptions") != current.get("descriptions")
    before_anchors = {axis: (low, high) for axis, low, high in previous["anchors"]}
    after_anchors = {axis: (low, high) for axis, low, high in current["anchors"]}
    anchors_changed = sorted(
        axis
        for axis in set(before_anchors) & set(after_anchors)
        if before_anchors[axis] != after_anchors[axis]
    )
    rho_changed = {
        axis: [previous["rho"].get(axis), value]
        for axis, value in current["rho"].items()
        if not _same(previous["rho"].get(axis), value)
    }
    before_states, after_states = (
        previous.get("factor_states", {}),
        current.get("factor_states", {}),
    )
    status_changed = {
        axis: [before_states.get(axis), after_states.get(axis)]
        for axis in before_states.keys() | after_states.keys()
        if before_states.get(axis) != after_states.get(axis)
    }
    ignored_rho = {
        axis: change
        for axis, change in rho_changed.items()
        if before_states.get(axis) == after_states.get(axis) == "confirmed"
        and axis in previous.get("factor_values", {})
        and axis in current.get("factor_values", {})
        and _same(previous["factor_values"][axis], current["factor_values"][axis])
    }
    rho_changed = {axis: change for axis, change in rho_changed.items() if axis not in ignored_rho}
    detail = {
        "axes_added": sorted(set(current["axes"]) - set(previous["axes"])),
        "axes_removed": sorted(set(previous["axes"]) - set(current["axes"])),
        "anchors_changed": anchors_changed,
        "answered": answered,
        "question_before": previous["question"],
        "question_after": current["question"],
        "action_before": previous["action"],
        "action_after": current["action"],
        "rho_changed": rho_changed,
        "rho_ignored_confirmed": ignored_rho,
        "factor_status_changed": status_changed,
        "posterior_changed": posterior_changed,
        "descriptions_changed": descriptions_changed,
        "acquisition_changed": gate_changed,
    }
    return bool(
        axes_changed
        or anchors_changed
        or descriptions_changed
        or answered
        or posterior_changed
        or rho_changed
        or status_changed
    ), detail


def disclosure_moved(previous: dict, current: dict) -> tuple[bool, dict]:
    """Did the round produce something the user needs to know?

    A new constraint is the case this term exists for: research can surface a hard requirement
    the user never stated, which moves neither the view's shape nor the estimated question. A
    branch promoted to primary is the other: it became decision-critical this round.
    """
    new_constraints = sorted(set(current["constraints"]) - set(previous["constraints"]))
    dropped_constraints = sorted(set(previous["constraints"]) - set(current["constraints"]))
    promoted = sorted(
        concept
        for concept, role in current["roles"].items()
        if role == "primary" and previous["roles"].get(concept) != "primary"
    )
    detail = {
        "constraints_added": new_constraints,
        "constraints_removed": dropped_constraints,
        "promoted_to_primary": promoted,
        "pending_ask": current.get("action") == "ask",
    }
    return bool(new_constraints or dropped_constraints or promoted or detail["pending_ask"]), detail


def observe(
    round_no: int, previous: dict | None, current: dict, narrative: tuple, dispersion: float = 0.0
) -> RoundSignals:
    """Assemble one round's signals. `narrative` is `(moved, detail)` from the structure side."""
    moved, detail = narrative
    if previous is None:
        # The first observed round has nothing to compare against. Treat it as movement so a
        # run can never declare convergence from a single quiet round it never measured.
        return RoundSignals(
            round_no,
            moved,
            True,
            True,
            detail,
            {"baseline": "first observed round"},
            {"baseline": "first observed round"},
            dispersion,
        )
    estimate, estimate_detail = estimate_moved(previous, current)
    disclosure, disclosure_detail = disclosure_moved(previous, current)
    return RoundSignals(
        round_no,
        moved,
        estimate,
        disclosure,
        detail,
        estimate_detail,
        disclosure_detail,
        dispersion,
    )


def consecutive(signals: list[RoundSignals], rule: str) -> int:
    """Trailing consecutive rounds that satisfy one stopping rule.

    Consecutive by *round number*, not by position in this list: a round the joint rule could not
    judge is absent from `signals`, and two quiet rounds separated by an unobserved one must not
    be counted as a streak. We do not know whether the missing round was quiet.
    """
    if rule not in ("joint", "world", "user"):
        raise ValueError(f"unknown stopping rule: {rule}")
    count, previous = 0, None
    for item in reversed(signals):
        if previous is not None and item.round != previous - 1:
            break
        if rule == "joint":
            ok = item.quiet
        elif rule == "world":
            ok = not item.narrative
        else:
            ok = not item.user_side
        if not ok:
            break
        count += 1
        previous = item.round
    return count

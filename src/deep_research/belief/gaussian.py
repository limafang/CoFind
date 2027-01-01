"""Continuous user preferences, epistemic covariance, and separate expression rho.

Answers use importance reweighting followed by Gaussian moment projection. This is
an approximate posterior, not conjugate inference for arbitrary LLM likelihoods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
import itertools
import math
import random
from statistics import NormalDist
from .state import Axis, Particle, UserBelief
from ..utils.numbers import finite, probability


def cholesky(matrix: list[list[float]]) -> list[list[float]]:
    """Small positive-semidefinite matrices, including deterministic dimensions."""
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            remainder = matrix[i][j] - sum(result[i][k] * result[j][k] for k in range(j))
            if i == j:
                if remainder < -1e-10:
                    raise ValueError("covariance must be positive semidefinite")
                result[i][j] = math.sqrt(max(0.0, remainder))
            elif result[j][j] > 0:
                result[i][j] = remainder / result[j][j]
            elif abs(remainder) > 1e-10:
                raise ValueError("covariance must be positive semidefinite")
    return result


@dataclass
class GaussianBelief(UserBelief):
    axes: list[Axis]
    mean: list[float]
    covariance: list[list[float]]
    # Explicit text constraints accompany every projection prompt. They are not
    # numeric truncation bounds, and are never inferred from a sampled preference.
    constraints: list[str] = field(default_factory=list)
    covariance_mode: str = "diagonal"
    variance_floor: float = 1e-4
    observations: list[dict] = field(default_factory=list)
    revision: int = 0

    def validate(self) -> None:
        self.validate_axes()
        n = len(self.axes)
        if any(not isinstance(s, str) or not s.strip() for a in self.axes for s in (a.low, a.high)):
            raise ValueError("Gaussian axes need low (-2) and high (+2) coordinate anchors")
        if (
            len(self.mean) != n
            or len(self.covariance) != n
            or any(len(row) != n for row in self.covariance)
        ):
            raise ValueError("mean and covariance must match axis order and dimension")
        for x in self.mean:
            finite(x)
        if self.covariance_mode not in {"diagonal", "full"}:
            raise ValueError("unknown covariance mode")
        if finite(self.variance_floor) < 0:
            raise ValueError("variance floor must be nonnegative")
        for i, row in enumerate(self.covariance):
            for j, value in enumerate(row):
                finite(value)
                if i == j and value < 0:
                    raise ValueError("variance must be nonnegative")
                if not math.isclose(value, self.covariance[j][i], rel_tol=1e-9, abs_tol=1e-10):
                    raise ValueError("covariance must be symmetric")
                if self.covariance_mode == "diagonal" and i != j and value != 0:
                    raise ValueError("diagonal mode cannot contain correlations")
        cholesky(self.covariance)
        if not isinstance(self.constraints, list) or any(
            not isinstance(c, str) or not c.strip() for c in self.constraints
        ):
            raise ValueError("constraints must be explicit nonempty statements")

    def to_dict(self) -> dict:
        return {"type": "gaussian", "version": 1, **asdict(self)}

    def estimation_parameters(self) -> dict:
        data = self.to_dict()
        return {key: data[key] for key in ("axes", "mean", "covariance")}

    def with_estimate(self, parameters: dict) -> GaussianBelief:
        return self._estimated_candidate(parameters, {"axes", "mean", "covariance"})

    @classmethod
    def from_dict(cls, data: dict) -> GaussianBelief:
        # A loaded belief owns its state. Counterfactual branches must never share
        # observations, covariance rows or constraints with their source snapshot.
        data = deepcopy(data)
        fields = {k: v for k, v in data.items() if k not in {"type", "version", "axes"}}
        value = cls(axes=[Axis(**a) for a in data["axes"]], **fields)
        value.validate()
        return value

    def sample(self, count: int, seed: int = 0, extreme: bool = False) -> list[Particle]:
        self.validate()
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("sample count must be a positive integer")
        n = len(self.axes)
        factor = cholesky(self.covariance)
        rng = random.Random(seed)
        if extreme:
            # Deterministic +/-2 sigma probes along covariance-factor columns.
            # Zero mass prevents accidentally mixing stress tests into expectation.
            noise = [
                [sign * 2.0 if i == d else 0.0 for i in range(n)]
                for d in range(n)
                for sign in (-1, 1)
            ][:count]
        else:
            noise = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(count)]
        return [
            Particle(
                ("stress" if extreme else "s") + str(k),
                {
                    a.id: self.mean[i] + sum(factor[i][j] * z[j] for j in range(n))
                    for i, a in enumerate(self.axes)
                },
                0.0 if extreme else 1.0 / count,
            )
            for k, z in enumerate(noise)
        ]

    def expectation_samples(self, count: int = 32, seed: int = 0) -> list[Particle]:
        return self.sample(count, seed)

    def balanced_samples(self, count: int = 6, seed: int = 0) -> list[Particle]:
        """Equal-weight, antithetic Latin-hypercube Gaussian approximation.

        Every whitened coordinate is stratified; no axis is discarded by a top-k cut.
        Small budgets approximate joint dependence poorly: these are not exact cell masses.
        """
        self.validate()
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError("balanced sampling needs at least two points")
        factor = cholesky(self.covariance)
        if not any(self.covariance[i][i] > 0 for i in range(len(self.axes))):
            return [
                Particle("balanced-center", dict(zip((a.id for a in self.axes), self.mean)), 1.0)
            ]
        rng, normal = random.Random(seed), NormalDist()
        rows = [[0.0] * len(self.axes) for _ in range(count)]
        half = count // 2
        used = set()
        for j in range(len(self.axes)):
            # Avoid identical/reversed columns when the budget allows it; otherwise a
            # question about one independent axis accidentally reveals another exactly.
            for _ in range(100):
                values = [normal.inv_cdf((k + 0.5) / count) for k in range(half)]
                rng.shuffle(values)
                values = [v * rng.choice((-1, 1)) for v in values]
                signature = min(tuple(values), tuple(-v for v in values))
                if signature not in used:
                    break
            used.add(signature)
            for k, value in enumerate(values):
                rows[k][j], rows[k + half][j] = value, -value
        return [
            Particle(
                f"balanced{i:03d}",
                {
                    axis.id: self.mean[j]
                    + sum(factor[j][k] * row[k] for k in range(len(self.axes)))
                    for j, axis in enumerate(self.axes)
                },
                1 / count,
            )
            for i, row in enumerate(rows)
        ]

    def stratified_samples(
        self, levels: int = 5, spread: float = 2.0, grid_axes: int = 2, budget: int | None = None
    ) -> list[Particle]:
        """Deterministic quadrature over the posterior, each point carrying its true mass.

        Two problems with plain Monte Carlo for the E step:

        * a low-probability but decisive state may be drawn once, or not at all, so the measured
          dispersion varies between runs (measured: 1-7 strong states out of 32, seed to seed);
        * the number of strong states is not controlled, so a threshold on the dispersion cannot
          be calibrated.

        Here the nodes sit at fixed positions ``0, +-spread/(levels//2), ...`` in the whitened
        space, placed so the outer nodes reach the "strong" band the renderer uses. Each node
        carries the mass of its own cell, with the outermost cells extending to infinity, so no
        probability is dropped. A small grid over the most uncertain axes adds the combinations
        the one-axis-at-a-time family cannot reach. Settled axes (variance near zero) contribute
        only the centre, so a converged belief costs fewer calls rather than the same 32.

        `budget` caps the number of points. Without it the count follows the number of uncertain
        axes (``1 + (levels-1) * axes`` plus the grid), which made the E step's cost an emergent
        function of how many axes the re-estimation happened to add: measured 25 -> 37 points,
        and 50 -> 74 model calls per round. The budget keeps the centre and then the most extreme
        directions, ranked by how far they move in real units, so the decisive tails survive the
        cut instead of the near-centre nodes that a probability ranking would keep.
        """
        self.validate()
        if isinstance(levels, bool) or not isinstance(levels, int) or levels < 3 or levels % 2 == 0:
            raise ValueError("levels must be an odd integer >= 3")
        if not finite(spread) or spread <= 0:
            raise ValueError("spread must be positive")
        if isinstance(grid_axes, bool) or not isinstance(grid_axes, int) or grid_axes < 0:
            raise ValueError("grid_axes must be a nonnegative integer")
        if budget is not None and (
            isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        ):
            raise ValueError("budget must be a positive integer")
        n = len(self.axes)
        ids = [axis.id for axis in self.axes]
        factor = cholesky(self.covariance)
        normal = NormalDist()
        half = levels // 2
        step = spread / half
        nodes = [(k - half) * step for k in range(levels)]
        edges = [(nodes[i] + nodes[i + 1]) / 2 for i in range(levels - 1)]
        masses = []
        for i in range(levels):
            low = float("-inf") if i == 0 else edges[i - 1]
            high = float("inf") if i == levels - 1 else edges[i]
            masses.append(normal.cdf(high) - normal.cdf(low))

        active = [i for i in range(n) if self.covariance[i][i] > 1e-2]
        if not active:
            return [
                Particle(
                    "strat-center", {axis.id: self.mean[i] for i, axis in enumerate(self.axes)}, 1.0
                )
            ]

        mass: dict[tuple, float] = {}

        def add(vector, weight):
            key = tuple(vector)
            mass[key] = mass.get(key, 0.0) + weight

        # One axis at a time: every uncertain axis reaches its outer nodes for sure.
        for i in active:
            for node, weight in zip(nodes, masses):
                vector = [0.0] * n
                vector[i] = node
                add(vector, weight / len(active))

        # A small grid over the most uncertain axes covers combinations.
        grid = sorted(active, key=lambda i: -self.covariance[i][i])[: min(grid_axes, n)]
        if levels > 3:
            keep = [0, half, levels - 1]
        else:
            keep = list(range(levels))
        while grid and len(keep) ** len(grid) > 27:
            grid = grid[:-1]
        if grid:
            for combo in itertools.product(keep, repeat=len(grid)):
                vector = [0.0] * n
                weight = 1.0
                for axis_index, node_index in zip(grid, combo):
                    vector[axis_index] = nodes[node_index]
                    weight *= masses[node_index]
                add(vector, weight)

        if budget is not None and len(mass) > budget:
            keep = [tuple([0.0] * n)] if tuple([0.0] * n) in mass else []
            for vector in sorted(mass, key=lambda v: (-self._reach(v), -mass[v], v)):
                if len(keep) >= budget:
                    break
                if vector not in keep:
                    keep.append(vector)
            mass = {vector: mass[vector] for vector in keep}

        total = sum(mass.values())
        out = []
        for index, (vector, weight) in enumerate(sorted(mass.items())):
            point = [
                self.mean[i] + sum(factor[i][j] * vector[j] for j in range(n)) for i in range(n)
            ]
            out.append(Particle(f"strat{index:03d}", dict(zip(ids, point)), weight / total))
        return out

    def _reach(self, whitened) -> float:
        """How far a quadrature node moves the belief in real units.

        A +-2 sigma step is equally extreme in every axis's *own* scale, so ranking by the
        whitened deviation alone cannot choose between axes. What differs is how much real
        movement that step buys, which is the deviation times the axis's own spread: the widest
        axes hold the extremes that can actually change a decision, and they are the ones a
        limited budget must keep.
        """
        return max(
            (abs(value) * math.sqrt(self.covariance[i][i]) for i, value in enumerate(whitened)),
            default=0.0,
        )

    def condition(
        self, likelihoods: dict[str, float], *, samples: list[Particle] | None = None
    ) -> dict:
        self.validate()
        if (
            not samples
            or len({s.id for s in samples}) != len(samples)
            or set(likelihoods) != {s.id for s in samples}
        ):
            raise ValueError("answer needs the exact audited inference samples and likelihood IDs")
        axis_ids = {a.id for a in self.axes}
        for s in samples:
            if set(s.preferences) != axis_ids:
                raise ValueError("answer sample axes do not match belief")
            for x in s.preferences.values():
                finite(x)
        weights = [probability(s.weight) for s in samples]
        if not math.isclose(sum(weights), 1, abs_tol=1e-6):
            raise ValueError("answer samples must have normalized posterior mass; no stress probes")
        ls = [probability(likelihoods[s.id]) for s in samples]
        weighted = [w * likelihood for w, likelihood in zip(weights, ls)]
        total = sum(weighted)
        if total <= 0:
            raise ValueError("answer incompatible with all samples; expand support before updating")
        posterior = [x / total for x in weighted]
        n = len(self.axes)
        informative = max(ls) != min(ls)
        mean, covariance = self.mean, self.covariance
        if informative:
            values = [[s.preferences[a.id] for a in self.axes] for s in samples]
            mean = [sum(p * v[i] for p, v in zip(posterior, values)) for i in range(n)]
            covariance = [
                [
                    sum(p * (v[i] - mean[i]) * (v[j] - mean[j]) for p, v in zip(posterior, values))
                    if i == j or self.covariance_mode == "full"
                    else 0.0
                    for j in range(n)
                ]
                for i in range(n)
            ]
            # Regularize finite-sample collapse, but keep truly deterministic axes fixed.
            for i in range(n):
                if self.covariance[i][i] > 0:
                    covariance[i][i] = max(
                        covariance[i][i], min(self.variance_floor, self.covariance[i][i])
                    )
                else:
                    mean[i] = self.mean[i]
                    for j in range(n):
                        covariance[i][j] = covariance[j][i] = 0.0
            candidate = GaussianBelief(
                self.axes,
                mean,
                covariance,
                self.constraints,
                self.covariance_mode,
                self.variance_floor,
            )
            candidate.validate()
        diagnostics = {
            "update": "importance_moment_projection" if informative else "uninformative",
            "sample_count": len(samples),
            "effective_sample_size": 1 / sum(p * p for p in posterior),
        }
        self.mean, self.covariance = mean, covariance
        return diagnostics

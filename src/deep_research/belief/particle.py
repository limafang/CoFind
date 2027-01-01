"""Finite user belief retained for legacy artifacts and controlled fixtures."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
import math
import random
from .state import Axis, Particle, UserBelief
from ..utils.numbers import finite, probability


def _is_preference_value(value) -> bool:
    """A particle coordinate is a named option or a finite number.

    `Particle.preferences` is declared `dict[str, str | float]`, and a model asked to
    re-estimate axes named like weights naturally answers with numbers. Validation used to
    require strings, so that answer was rejected twice and the whole user turn died; the
    renderer already handles numeric coordinates, so accept both.
    """
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, bool):
        return False
    try:
        finite(value)
    except ValueError:
        return False
    return True


@dataclass
class ParticleBelief(UserBelief):
    axes: list[Axis]
    particles: list[Particle]
    observations: list[dict] = field(default_factory=list)
    revision: int = 0

    def validate(self) -> None:
        self.validate_axes()
        ids = {a.id for a in self.axes}
        if not self.particles or len({p.id for p in self.particles}) != len(self.particles):
            raise ValueError("particles must have unique IDs")
        for p in self.particles:
            probability(p.weight)
            if (
                not p.id
                or set(p.preferences) != ids
                or any(not _is_preference_value(v) for v in p.preferences.values())
            ):
                raise ValueError("every particle must specify every axis")
        if not math.isclose(sum(p.weight for p in self.particles), 1, abs_tol=1e-6):
            raise ValueError("particle weights must sum to one")

    def to_dict(self) -> dict:
        return {"type": "particles", "version": 1, **asdict(self)}

    def estimation_parameters(self) -> dict:
        data = self.to_dict()
        return {key: data[key] for key in ("axes", "particles")}

    def with_estimate(self, parameters: dict) -> ParticleBelief:
        return self._estimated_candidate(parameters, {"axes", "particles"})

    @classmethod
    def from_dict(cls, data: dict) -> ParticleBelief:
        from copy import deepcopy

        data = deepcopy(data)
        value = cls(
            [Axis(**a) for a in data["axes"]],
            [Particle(**p) for p in data["particles"]],
            data.get("observations", []),
            data.get("revision", 0),
        )
        value.validate()
        return value

    def sample(self, count: int, seed: int = 0, extreme: bool = False) -> list[Particle]:
        """Extreme states are stress probes, never weighted as posterior draws."""
        self.validate()
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("sample count must be a positive integer")
        active = [p for p in self.particles if p.weight > 0]
        if extreme:
            return [
                Particle(p.id, dict(p.preferences), 0.0)
                for p in sorted(active, key=lambda p: (p.weight, p.id))[:count]
            ]
        draws = random.Random(seed).choices(active, weights=[p.weight for p in active], k=count)
        return [
            Particle(f"{p.id}_draw{i}", dict(p.preferences), 1.0 / count)
            for i, p in enumerate(draws)
        ]

    def expectation_samples(self, count: int = 32, seed: int = 0) -> list[Particle]:
        """Enumerate finite support exactly; do not resample it for inference."""
        self.validate()
        return [Particle(p.id, dict(p.preferences), p.weight) for p in self.particles]

    def condition(
        self, likelihoods: dict[str, float], *, samples: list[Particle] | None = None
    ) -> dict:
        self.validate()
        if samples is not None and samples != self.expectation_samples():
            raise ValueError("answer samples do not match current particle belief")
        if set(likelihoods) != {p.id for p in self.particles}:
            raise ValueError("likelihood for every particle required")
        weights = [p.weight * probability(likelihoods[p.id]) for p in self.particles]
        total = sum(weights)
        if total <= 0:
            raise ValueError(
                "answer incompatible with all particles; expand hypotheses before updating"
            )
        for p, weight in zip(self.particles, weights):
            p.weight = weight / total
        return {}

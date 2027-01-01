"""Shared user-state types and observation boundary; distributions live separately."""

from __future__ import annotations

from abc import abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from .base import BaseBelief


from ..utils.numbers import probability


@dataclass
class Axis:
    id: str
    description: str
    rho: float = 0.0
    low: str = ""  # Meaning of latent coordinate -2 (Gaussian beliefs).
    high: str = ""  # Meaning of latent coordinate +2; zero is the midpoint.


@dataclass
class Particle:
    """Weighted quadrature point / sample, never a confirmed user profile."""

    id: str
    preferences: dict[str, str | float]
    weight: float


class UserBelief(BaseBelief[Particle]):
    axes: list[Axis]
    observations: list[dict]
    revision: int

    def validate_axes(self) -> None:
        ids = {a.id for a in self.axes}
        if len(ids) != len(self.axes) or any(
            not isinstance(a.id, str)
            or not a.id.strip()
            or not isinstance(a.description, str)
            or not a.description.strip()
            for a in self.axes
        ):
            raise ValueError("axes must have unique nonempty IDs and descriptions")
        for a in self.axes:
            probability(a.rho)
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 0
        ):
            raise ValueError("revision must be a nonnegative integer")

    def preference_context(self) -> dict:
        """Projection judgments cannot use expression estimates as preferences."""
        snapshot = self.to_dict()
        snapshot.pop("revision", None)
        for axis in snapshot["axes"]:
            axis.pop("rho", None)
        snapshot["observations"] = [
            o
            for o in snapshot.get("observations", [])
            if o.get("kind") not in {"reveal", "exposure", "reestimate"}
        ]
        return snapshot

    @abstractmethod
    def expectation_samples(self, count: int = 32, seed: int = 0) -> list[Particle]:
        """Normalized integration points: exact support or posterior Monte Carlo."""

    @abstractmethod
    def estimation_parameters(self) -> dict:
        """Complete replaceable parameterization, including axis definitions and rho."""

    @abstractmethod
    def with_estimate(self, parameters: dict) -> UserBelief:
        """Return a validated new distribution; never mutate the current state."""

    def _estimated_candidate(self, parameters: dict, fields: set[str]):
        if not isinstance(parameters, dict) or set(parameters) != fields:
            extra = sorted(set(parameters) - fields) if isinstance(parameters, dict) else []
            missing = (
                sorted(fields - set(parameters)) if isinstance(parameters, dict) else sorted(fields)
            )
            raise ValueError(
                "re-estimation requires ONLY "
                + ", ".join(sorted(fields))
                + f"; forbidden extra fields: {extra}; missing fields: {missing}"
            )
        axes = parameters["axes"]
        required = {"id", "description", "low", "high", "rho"}
        if not isinstance(axes, list) or any(
            not isinstance(a, dict) or set(a) != required for a in axes
        ):
            raise ValueError(
                "estimated axes must explicitly include id, description, low, high and rho"
            )
        # Configuration, explicit constraints and recorded history are retained by
        # the application, never supplied or overwritten by a model estimate.
        return type(self).from_dict({**self.to_dict(), **deepcopy(parameters)})

    def answer(
        self,
        question: str,
        text: str,
        likelihoods: dict[str, float],
        source: str = "human",
        *,
        samples: list[Particle] | None = None,
    ) -> None:
        """External-answer observation over the distribution's numerical condition()."""
        if source not in {"human", "simulator"} or not text.strip():
            raise ValueError("a nonempty external answer and valid source are required")
        diagnostics = self.condition(likelihoods, samples=samples)
        self.observations.append(
            {"kind": "answer", "question": question, "text": text, "source": source, **diagnostics}
        )
        self.revision += 1

    def reveal(self, updates: dict[str, float], shown_claim_ids: list[str]) -> None:
        self.validate()
        if not shown_claim_ids:
            raise ValueError("reveal requires evidence actually shown to the user")
        axes = {a.id: a for a in self.axes}
        if not set(updates) <= axes.keys():
            raise ValueError("unknown reveal axis")
        values = {key: probability(value) for key, value in updates.items()}
        for key, value in values.items():
            axes[key].rho = value
        self.observations.append(
            {"kind": "reveal", "claim_ids": list(shown_claim_ids), "rho": values}
        )
        self.revision += 1

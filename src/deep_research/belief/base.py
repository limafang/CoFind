"""Distribution contract, independent of user roles, LLMs and graph storage."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

Sample = TypeVar("Sample")


class BaseBelief(ABC, Generic[Sample]):
    """A belief is a distribution; drawing hypotheses is never an observation."""

    @abstractmethod
    def validate(self) -> None:
        """Reject invalid distribution parameters without repairing them silently."""

    @abstractmethod
    def sample(self, count: int, seed: int = 0, extreme: bool = False) -> list[Sample]:
        """Draw reproducible hypotheses; stress probes are not posterior draws."""

    @abstractmethod
    def to_dict(self) -> dict:
        """Return a detached, JSON-serializable snapshot with a type discriminator."""

    @abstractmethod
    def condition(self, likelihoods: dict[str, float], *, samples=None) -> dict:
        """Apply a numerical likelihood update and return diagnostics, without user I/O."""

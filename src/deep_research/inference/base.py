"""Replaceable, model-free joint graph/user scoring contract."""

from abc import ABC, abstractmethod


class BaseInference(ABC):
    @abstractmethod
    def assess(self, belief, votes, questions, research_value=0.05, *, samples=None): ...

    @abstractmethod
    def decide(self, assessment) -> str: ...

"""Replaceable user-state estimation, separate from the respondent channel."""

from abc import ABC, abstractmethod


class BaseUserModel(ABC):
    @abstractmethod
    def initialize(self, query, context): ...

    @abstractmethod
    def evaluate(self, belief, claims, research_value, projection=None): ...

    @abstractmethod
    def reestimate(self, belief, request):
        """Re-estimate all parameters after research or an actual answer, before E."""

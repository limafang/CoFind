"""Respondents receive displayed claims and question text, never inferred states."""

from abc import ABC, abstractmethod


class BaseUserChannel(ABC):
    source = "human"

    @abstractmethod
    def show(self, claims) -> bool: ...

    @abstractmethod
    def ask(self, question): ...


class CallbackUserChannel(BaseUserChannel):
    """Channel implementation for applications supplying show/ask functions."""

    def __init__(self, show=None, ask=None, source="human"):
        if source not in {"human", "simulator"}:
            raise ValueError("invalid respondent source")
        self._show, self._ask, self.source = show, ask, source

    def show(self, claims):
        return bool(self._show and self._show(claims))

    def ask(self, question):
        return self._ask(question) if self._ask else None

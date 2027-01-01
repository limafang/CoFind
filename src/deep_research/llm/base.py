"""Text request/repair contract, independent of research roles and provider tools."""

from abc import ABC, abstractmethod
from ..prompts.repair import render_json_repair


class BaseLLM(ABC):
    @abstractmethod
    def run(self, prompt: str) -> str: ...

    def repair(self, raw: str, error: str) -> str:
        return self.run(render_json_repair(raw, error))

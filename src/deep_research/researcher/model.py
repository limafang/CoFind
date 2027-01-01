"""Research via an injected text model; owns response parsing and repair."""

from .base import BaseResearcher, ResearchRequest, ResearchBatch
from .parsing import parse_response
from ..utils.logging import NullObserver, shorten
from ..utils.trace import action_scope


class ModelResearcher(BaseResearcher):
    def __init__(self, backend, repairer=None, observer=None):
        self.backend = backend
        self.repairer = repairer or backend
        self.observer = observer or NullObserver()

    def research(self, request: ResearchRequest) -> ResearchBatch:
        prompt = request.render()
        result = ResearchBatch(None, prompt)
        try:
            with action_scope(self.observer, "research.expand", round=request.round_no):
                result.raw_response = self.backend.run(prompt)
            result.response = parse_response(result.raw_response)
        except Exception as exc:
            result.error = str(exc)
            self.observer.emit(
                "response.invalid",
                f"Round {request.round_no} response invalid; asking the repair model: {shorten(result.error)}",
                round=request.round_no,
            )
            try:
                repaired = self.repairer.repair(result.raw_response, result.error)
                result.response = parse_response(repaired)
                result.raw_response = repaired
                self.observer.emit(
                    "response.repaired",
                    f"Round {request.round_no} response repaired",
                    round=request.round_no,
                )
            except Exception as repair_exc:
                result.errors.append(
                    f"round {request.round_no}: {result.error}; repair failed: {repair_exc}"
                )
                self.observer.emit(
                    "response.repair_failed",
                    f"Round {request.round_no} repair failed: {shorten(repair_exc)}",
                    round=request.round_no,
                )
        return result

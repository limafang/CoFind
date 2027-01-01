"""Offline research batches through the same workflow and result contract."""

import json
from .base import BaseResearcher, ResearchRequest, ResearchBatch
from .parsing import parse_response


class ReplayResearcher(BaseResearcher):
    def __init__(self, batches):
        self.batches = list(batches)
        if not self.batches:
            raise ValueError("replay requires at least one batch")
        self.requests = []

    def research(self, request: ResearchRequest) -> ResearchBatch:
        self.requests.append(request)
        # Repeat the final fixture just like the legacy scripted research provider.
        value = self.batches[min(len(self.requests) - 1, len(self.batches) - 1)]
        raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        try:
            return ResearchBatch(parse_response(raw), request.render(), raw)
        except (ValueError, TypeError, KeyError) as exc:
            return ResearchBatch(
                None, request.render(), raw, str(exc), [f"round {request.round_no}: {exc}"]
            )

"""Model request/response auditing shared by CLI and simulator runs."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from .base import BaseLLM
from ..prompts.repair import render_json_repair
from ..prompts.user import PROMPT_VERSION as USER_PROMPT_VERSION
from ..prompts.graph import PROMPT_VERSION as GRAPH_PROMPT_VERSION
from ..recorder import RunRecorder
from ..utils.logging import NullObserver
from ..utils.trace import trace_context


class AuditedModel(BaseLLM):
    def __init__(self, model, path, *, repair_renderer=render_json_repair):
        self.model, self.path = model, Path(path)
        self.observer = getattr(model, "observer", None) or NullObserver()
        self.recorder = RunRecorder(self.path.parent)
        self.repair_renderer = repair_renderer

    def run(self, prompt):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **trace_context.get(),
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_version": (
                trace_context.get().get("prompt_version")
                or (
                    USER_PROMPT_VERSION
                    if prompt.startswith("User action:")
                    else GRAPH_PROMPT_VERSION
                    if prompt.startswith("You are the argument projection editor.")
                    else GRAPH_PROMPT_VERSION
                    if trace_context.get().get("action", "").startswith("user.structure")
                    else "2026-09-09.v1"
                )
            ),
        }
        try:
            if getattr(self, "frozen_prefix", None):
                prior = self.frozen_prefix.pop(0)
                assert prior["action"] == record["action"] and prior["prompt"] == prompt, (
                    prior["action"],
                    record["action"],
                    prior["prompt_sha256"],
                    record["prompt_sha256"],
                )
                result = prior["response"]
                record["replayed"] = True
            else:
                result = self.model.run(prompt)
            record["response"] = result
            return result
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            self.recorder.model_call(self.path.name, record)

    def repair(self, raw, error):
        return self.run(self.repair_renderer(raw, error))

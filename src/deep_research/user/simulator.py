"""Hidden-state simulated respondent, isolated from the researcher's belief."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from ..prompts import simulator as default_prompts
from ..utils.json import extract_json
from ..utils.trace import action_scope, trace_context
from ..utils.numbers import probability
from .channel import BaseUserChannel
from ..recorder import RunRecorder


class LLMUserSimulator(BaseUserChannel):
    source = "simulator"
    prompts = default_prompts

    def __init__(self, persona: dict, model=None, *, scripted: bool = False, task: str = ""):
        if model is None and not scripted:
            raise ValueError(
                "LLMUserSimulator requires an LLM; scripted=True is for fixture tests only"
            )
        if model is not None and scripted:
            raise ValueError("choose LLM or scripted mode, not both")
        self.scripted = scripted
        if not isinstance(task, str):
            raise ValueError("simulator task must be text")
        self.task = task
        self.persona = deepcopy(persona)
        for key in ("public_context", "private_preferences", "initial_clarity"):
            if key not in persona:
                raise ValueError(f"missing persona field: {key}")
        self.clarity = probability(persona["initial_clarity"])
        self.model = model
        self.shown = []
        self.history = []
        self.transcript = []

    def show(self, claims: list[dict]) -> bool:
        # Only displayed statements enter the simulator. No graph, particle IDs,
        # posterior weights, intended question answers or judge scores are passed.
        statements = [str(c["statement"]) for c in claims]
        self.shown.extend(statements)
        if self.model:
            result = self._call(
                "observe", {"new_statements": statements}, self.prompts.OBSERVE_PROMPT
            )
            self.clarity = probability(result["clarity"])
        else:
            # Reproducible fixture: explicit exposure conditions, not a realism claim.
            cues = self.persona.get("clarifying_cues", [])
            if cues and all(
                any(cue.casefold() in s.casefold() for s in self.shown) for cue in cues
            ):
                self.clarity = 0.9
        self.transcript.append(
            {
                "event": "shown",
                "round": trace_context.get().get("round"),
                "claim_ids": [c.get("id") for c in claims],
                "statements": statements,
                "private_clarity": self.clarity,
            }
        )
        return True

    def ask(self, question: str) -> str:
        if self.model:
            result = self._call("answer", {"question": question}, self.prompts.ANSWER_PROMPT)
            answer = result["answer"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("simulator returned an empty answer")
        else:
            answer = (
                self.persona["clear_answer"]
                if self.clarity >= 0.6
                else self.persona.get("uncertain_answer", "我还不清楚，需要先了解具体差异。")
            )
        self.history.append({"question": question, "answer": answer})
        self.transcript.append(
            {"event": "answer", "question": question, "answer": answer, "source": "simulator"}
        )
        return answer

    def save(self, directory: Path):
        RunRecorder(directory).json(
            "simulator-private.json",
            {
                "mode": "scripted" if self.scripted else "llm",
                "persona": self.persona,
                "clarity": self.clarity,
                "transcript": self.transcript,
                **({"task": self.task} if self.task else {}),
            },
        )

    def _call(self, action, observation, instruction):
        observer = getattr(self.model, "observer", None)
        with action_scope(
            observer, "simulator." + action, prompt_version=self.prompts.PROMPT_VERSION
        ):
            data = {
                "private_persona": {
                    k: v
                    for k, v in self.persona.items()
                    if k not in {"clear_answer", "uncertain_answer", "clarifying_cues"}
                },
                "current_clarity": self.clarity,
                "shown_statements": self.shown,
                "dialogue": self.history,
                "observation": observation,
            }
            if self.task:
                data["task"] = self.task
            raw = self.model.run(self.prompts.render_simulator_prompt(instruction, data))
            if action != "answer":
                return extract_json(raw)
            # Only unwrap a complete answer envelope. Extracting a JSON fragment
            # from prose would silently discard the rest of the user's reply.
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("simulator returned an empty answer")
            fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.I | re.S)
            try:
                envelope = json.loads(fence.group(1) if fence else raw)
            except json.JSONDecodeError:
                envelope = None
            if isinstance(envelope, dict) and isinstance(envelope.get("answer"), str):
                return envelope
            if observer:
                observer.emit("simulator.answer_text", "Accepted simulator reply as text")
            return {"answer": raw}

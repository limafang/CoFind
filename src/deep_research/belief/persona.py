"""Render already sampled posterior states into personas in one model call.

Sampling, weights and posterior parameters remain untouched. The returned list uses
input order, so downstream graph calls need no model-generated IDs or reference maps.
"""

from dataclasses import asdict
import json
from ..prompts.persona import render_persona_prompt
from ..utils.trace import action_scope


def parse_personas(raw, count):
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    values = json.loads(text)
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(not isinstance(v, str) or not v.strip() for v in values)
    ):
        raise ValueError("personas must be a nonempty string per input sample, in order")
    return values


def render_personas(model, distribution, samples, *, background="", observations=()):
    if not samples:
        raise ValueError("persona rendering needs samples")
    axes = {axis["id"]: axis for axis in distribution["axes"]}
    records = []
    for sample in samples:
        record = asdict(sample)
        # Redundant endpoint labels remove cross-array lookup without changing samples.
        record["coordinate_meanings"] = [
            {
                "axis": axis,
                "value": value,
                "negative_end": axes[axis]["low"],
                "positive_end": axes[axis]["high"],
            }
            for axis, value in sample.preferences.items()
        ]
        records.append(record)
    data = {
        "background": background,
        "observed_answers": list(observations),
        "distribution": distribution,
        "samples": records,
    }
    prompt = render_persona_prompt(data)
    with action_scope(
        getattr(model, "observer", None),
        "user.personas",
        prompt_version="sampled-personas.v3",
        samples=len(samples),
    ):
        return parse_personas(model.run(prompt), len(samples))

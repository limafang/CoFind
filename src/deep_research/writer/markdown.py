from __future__ import annotations
import json
from typing import Any


def clean_markdown(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    if not text:
        raise ValueError("Pi returned an empty report")
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        raise ValueError("Pi returned JSON instead of Markdown report")
    return text

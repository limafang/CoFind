from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, TextIO


@dataclass(frozen=True)
class RunEvent:
    type: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)


class Observer(Protocol):
    def emit(self, event_type: str, message: str, **data: Any) -> None: ...


class NullObserver:
    def emit(self, event_type: str, message: str, **data: Any) -> None:
        pass


class CompositeObserver:
    def __init__(self, *observers: Observer):
        self.observers = observers

    def emit(self, event_type: str, message: str, **data: Any) -> None:
        for observer in self.observers:
            observer.emit(event_type, message, **data)


class JsonlObserver:
    """Append structured, prompt-free operational events for later debugging."""

    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not append:
            self.path.write_text("", encoding="utf-8")

    def emit(self, event_type: str, message: str, **data: Any) -> None:
        from .trace import trace_context

        event = RunEvent(event_type, message, data={**trace_context.get(), **data})
        from .files import append_jsonl

        append_jsonl(self.path, asdict(event))


class ConsoleObserver:
    def __init__(self, verbose: bool = False, stream: TextIO | None = None):
        self.verbose = verbose
        self.stream = stream or sys.stderr

    def emit(self, event_type: str, message: str, **data: Any) -> None:
        if event_type == "pi.stderr" and not self.verbose:
            return
        now = datetime.now().astimezone().strftime("%H:%M:%S")
        detail = ""
        if self.verbose and data:
            safe = {
                key: value for key, value in data.items() if key not in {"prompt", "raw_response"}
            }
            if safe:
                detail = " " + json.dumps(safe, ensure_ascii=False, default=str)
        print(f"[{now}] {message}{detail}", file=self.stream, flush=True)


def search_queries(args: Any) -> list[str]:
    """Extract the actual search strings from a tool call.

    link ② ("does an answer change what gets researched next?") can only be measured if the
    queries are recorded. They are the one artefact that shows the research direction, and
    `summarize_tool_args` truncates them for the console line, so keep them separately.
    """
    if not isinstance(args, dict):
        return []
    raw = args.get("queries") or args.get("query")
    if raw is None:
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out = []
    for item in items:
        text = shorten(item, 400)
        if text:
            out.append(text)
    return out


def shorten(value: Any, limit: int = 180) -> str:
    text = str(value).replace("\n", " ").strip()
    text = re.sub(
        r"(?i)(api[_-]?key|access[_-]?token|auth[_-]?token|password|secret)(\s*[=:]\s*)([^\s,;]+)",
        r"\1\2[REDACTED]",
        text,
    )
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_tool_args(args: Any) -> str:
    if not isinstance(args, dict):
        return shorten(args)
    preferred = ("command", "query", "url", "path", "file_path", "pattern")
    selected = {key: shorten(args[key], 120) for key in preferred if key in args}
    if not selected:
        selected = {str(key): shorten(value, 80) for key, value in list(args.items())[:3]}
    return shorten(json.dumps(selected, ensure_ascii=False), 220)

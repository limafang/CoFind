from __future__ import annotations
from ..llm.base import BaseLLM

import json
import os
from ..prompts.repair import render_pi_repair
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils.logging import NullObserver, Observer, search_queries, shorten, summarize_tool_args


@dataclass
class PiBackend(BaseLLM):
    provider: str = "deepseek"
    model: str = "deepseek-v4-flash"
    thinking: str = "medium"
    timeout_seconds: int = 300
    executable: str = "pi"
    observer: Observer | None = None
    session_file: str | Path | None = None

    def _invoke(
        self,
        prompt: str,
        *,
        thinking: str | None = None,
        env_overrides: dict[str, str] | None = None,
        session_file: str | Path | None = None,
    ) -> str:
        observer = self.observer or NullObserver()
        executable = shutil.which(self.executable) or self.executable
        session_args = ["--no-session"]
        active_session = self.session_file if session_file is None else session_file
        session_path = None
        if active_session is not None:
            session_path = Path(active_session).resolve()
            session_path.parent.mkdir(parents=True, exist_ok=True)
            session_args = ["--session", str(session_path)]
        active_thinking = thinking or self.thinking
        command = [
            executable,
            "--mode",
            "json",
            *session_args,
            "--no-context-files",
            "--tools",
            "web_search,web_read",
            "--provider",
            self.provider,
            "--model",
            self.model,
            "--thinking",
            active_thinking,
            "-p",
            "--",
            prompt,
        ]
        observer.emit(
            "pi.started",
            f"Pi started · {self.provider}/{self.model} · thinking={active_thinking}",
            session_file=str(session_path) if session_path is not None else None,
        )
        started = time.monotonic()
        env = {**os.environ, **env_overrides} if env_overrides else None
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env
        )
        lines: queue.Queue[tuple[str, str | None]] = queue.Queue()

        def read_stream(name: str, stream: Any) -> None:
            try:
                for line in stream:
                    lines.put((name, line.rstrip("\n")))
            finally:
                lines.put((name, None))

        threading.Thread(target=read_stream, args=("stdout", process.stdout), daemon=True).start()
        threading.Thread(target=read_stream, args=("stderr", process.stderr), daemon=True).start()
        closed: set[str] = set()
        stderr: list[str] = []
        final_output = ""
        activity: set[str] = set()
        tool_started: dict[str, float] = {}
        while len(closed) < 2:
            remaining = self.timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                process.kill()
                process.wait()
                process.stdout.close()
                process.stderr.close()
                observer.emit("pi.timeout", f"Pi timed out after {self.timeout_seconds}s")
                raise TimeoutError(f"Pi timed out after {self.timeout_seconds}s")
            try:
                name, line = lines.get(timeout=min(0.25, remaining))
            except queue.Empty:
                continue
            if line is None:
                closed.add(name)
                continue
            if name == "stderr":
                stderr.append(line)
                observer.emit("pi.stderr", f"Pi: {shorten(line)}")
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                observer.emit("pi.protocol_warning", f"Pi emitted non-JSON output: {shorten(line)}")
                continue
            event_type = event.get("type", "")
            if event_type == "turn_start":
                observer.emit(
                    "pi.turn.started", f"Pi turn {int(event.get('turnIndex', 0)) + 1} started"
                )
            elif event_type == "tool_execution_start":
                tool = str(event.get("toolName", "tool"))
                args = event.get("args", {})
                tool_started[str(event.get("toolCallId", ""))] = time.monotonic()
                observer.emit(
                    "pi.tool.started",
                    f"Pi → {tool} {summarize_tool_args(args)}",
                    tool=tool,
                    queries=search_queries(args),
                )
            elif event_type == "tool_execution_end":
                tool = str(event.get("toolName", "tool"))
                failed = bool(event.get("isError"))
                tool_elapsed = time.monotonic() - tool_started.pop(
                    str(event.get("toolCallId", "")), time.monotonic()
                )
                observer.emit(
                    "pi.tool.finished",
                    f"Pi ← {tool} {'failed' if failed else 'done'} · {tool_elapsed:.1f}s",
                    tool=tool,
                    failed=failed,
                    elapsed_seconds=round(tool_elapsed, 3),
                )
            elif event_type == "auto_retry_start":
                observer.emit(
                    "pi.retry",
                    f"Pi retry {event.get('attempt')}/{event.get('maxAttempts')} in {event.get('delayMs', 0) / 1000:g}s",
                )
            elif event_type in {"auto_compaction_start", "auto_compaction_end"}:
                observer.emit(
                    "pi.compaction",
                    f"Pi {event_type}",
                    phase=event_type,
                    reason=event.get("reason"),
                    aborted=event.get("aborted"),
                    error=event.get("errorMessage"),
                )
            elif event_type == "message_update":
                subtype = event.get("assistantMessageEvent", {}).get("type", "")
                if subtype in {"thinking_start", "thinking_delta"} and "thinking" not in activity:
                    activity.add("thinking")
                    observer.emit("pi.thinking", "Pi is reasoning…")
                elif subtype in {"text_start", "text_delta"} and "writing" not in activity:
                    activity.add("writing")
                    observer.emit("pi.writing", "Pi is composing its structured response…")
            elif event_type == "message_end":
                message = event.get("message", {})
                if message.get("role") == "assistant":
                    final_output = "\n".join(
                        part.get("text", "")
                        for part in message.get("content", [])
                        if part.get("type") == "text"
                    ).strip()
                    usage = message.get("usage", {})
                    observer.emit(
                        "pi.turn.finished",
                        "Pi turn finished",
                        input_tokens=usage.get("input"),
                        output_tokens=usage.get("output"),
                        cache_read_tokens=usage.get("cacheRead"),
                        total_tokens=usage.get("totalTokens"),
                    )

        return_code = process.wait()
        process.stdout.close()
        process.stderr.close()
        elapsed = time.monotonic() - started
        if return_code != 0:
            detail = ("\n".join(stderr) or final_output or f"pi exited with {return_code}").strip()
            observer.emit("pi.failed", f"Pi failed after {elapsed:.1f}s: {shorten(detail)}")
            raise RuntimeError(detail)
        if not final_output:
            detail = "Pi JSON stream did not contain a final assistant response"
            observer.emit("pi.failed", detail)
            raise RuntimeError(detail)
        observer.emit(
            "pi.finished", f"Pi finished in {elapsed:.1f}s", elapsed_seconds=round(elapsed, 3)
        )
        return final_output

    def run(
        self,
        prompt: str,
        *,
        thinking: str | None = None,
        env_overrides: dict[str, str] | None = None,
        session_file: str | Path | None = None,
    ) -> str:
        return self._invoke(
            prompt, thinking=thinking, env_overrides=env_overrides, session_file=session_file
        )

    def repair(self, raw: str, error: str) -> str:
        return self._invoke(render_pi_repair(raw, error))

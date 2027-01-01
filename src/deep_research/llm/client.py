"""Tool-free LLM for organizing claims, projections, and report synthesis."""

from __future__ import annotations

import json
from contextvars import copy_context
import threading
from .base import BaseLLM
from ..prompts.repair import render_json_repair
import os
import shlex
import time
from http.client import HTTPException
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..utils.logging import NullObserver, Observer


class NetworkFailure(RuntimeError):
    """A transport failure or an exceeded deadline: retryable, unlike a schema failure."""


@dataclass
class LLMClient(BaseLLM):
    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_seconds: int = 180
    observer: Observer = field(default_factory=NullObserver)
    max_tokens: int = 32768
    thinking: bool | None = None
    # Wall-clock bound across socket operations.
    deadline_seconds: int = 240
    # Transport failures are transient often enough to be worth one more attempt; a lost round
    # also costs its convergence observation, which is the thing a long run exists to collect.
    network_attempts: int = 2
    stream: bool = False
    reasoning_effort: str | None = None
    action_efforts: dict[str, str] = field(default_factory=dict)
    # DashScope/Qwen uses a separate flag; omit for providers that do not use it.
    enable_thinking: bool | None = None
    # LiteLLM response cache, distinct from provider prefix/KV caching.
    # Keep existing providers unchanged unless explicitly requested.
    response_cache: str = "provider-default"

    @classmethod
    def from_env(
        cls, env_file: str | Path = ".env", observer: Observer | None = None, *, use_environ=True
    ) -> "LLMClient":
        values = {}
        path = Path(env_file)
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip().removeprefix("export ")
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() not in {
                    "LLM_MODEL_NAME",
                    "LLM_BASE_URL",
                    "LLM_API_KEY",
                    "LLM_RESPONSE_CACHE",
                }:
                    continue
                parts = shlex.split(value, comments=True)
                values[key.strip()] = " ".join(parts)
        if use_environ:
            values.update(
                {
                    k: os.environ[k]
                    for k in ("LLM_MODEL_NAME", "LLM_BASE_URL", "LLM_API_KEY", "LLM_RESPONSE_CACHE")
                    if k in os.environ
                }
            )
        missing = [
            k for k in ("LLM_MODEL_NAME", "LLM_BASE_URL", "LLM_API_KEY") if not values.get(k)
        ]
        if missing:
            raise ValueError("Missing organizer configuration: " + ", ".join(missing))
        return cls(
            values["LLM_MODEL_NAME"],
            values["LLM_BASE_URL"],
            values["LLM_API_KEY"],
            observer=observer or NullObserver(),
            thinking=True if values["LLM_MODEL_NAME"] == "deepseek-v4-flash" else None,
            stream=values["LLM_MODEL_NAME"] == "deepseek-v4-flash",
            response_cache=values.get("LLM_RESPONSE_CACHE", "provider-default"),
        )

    def run(self, prompt: str) -> str:
        from ..utils.trace import trace_context

        if self.response_cache not in ("provider-default", "bypass"):
            raise ValueError("response_cache must be provider-default or bypass")
        effort = self.action_efforts.get(trace_context.get().get("action"), self.reasoning_effort)
        if effort is not None and effort not in ("none", "low", "high", "max"):
            raise ValueError("reasoning_effort must be none, low, high or max")
        if self.thinking is False and effort not in (None, "none"):
            raise ValueError("enabled reasoning effort conflicts with disabled thinking")
        started = time.monotonic()
        self.observer.emit(
            "llm.started",
            f"Organizer LLM started · {self.model}",
            model=self.model,
            max_tokens=self.max_tokens,
            reasoning_effort=effort,
        )
        base = self.base_url.rstrip("/")
        endpoint = base if base.endswith("/chat/completions") else base + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
        }
        if self.response_cache == "bypass":
            payload["cache"] = {"no-cache": True, "no-store": True}
        if self.thinking is not None:
            payload["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
        if self.enable_thinking is not None:
            if type(self.enable_thinking) is not bool:
                raise ValueError("enable_thinking must be boolean when configured")
            if self.thinking is not None or effort is not None:
                raise ValueError("use one provider thinking control, not both")
            payload["enable_thinking"] = self.enable_thinking
        if effort is not None:
            payload["reasoning_effort"] = effort
            payload["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
        if self.stream:
            payload.update(stream=True, stream_options={"include_usage": True})
        request = Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
        )
        result = None
        for attempt in range(self.network_attempts):
            try:
                result = self._fetch(request)
                break
            except HTTPError as exc:
                # Do not include headers/body/URL, which can contain credentials.
                self.observer.emit(
                    "llm.failed", f"Organizer HTTP error {exc.code}", status=exc.code
                )
                raise RuntimeError(f"Organizer HTTP error {exc.code}") from None
            except (URLError, TimeoutError, HTTPException, NetworkFailure) as exc:
                self.observer.emit(
                    "llm.failed",
                    "Organizer network request failed",
                    attempt=attempt + 1,
                    error_type=type(exc).__name__,
                    failure_reason=str(exc) if isinstance(exc, NetworkFailure) else None,
                )
                if attempt + 1 >= self.network_attempts:
                    raise RuntimeError("Organizer network request failed") from None
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            self.observer.emit(
                "llm.failed",
                "Organizer response exceeded output token limit",
                finish_reason="length",
                usage=result.get("usage", {}),
                max_tokens=self.max_tokens,
            )
            raise ValueError("organizer response exceeded output token limit")
        content = choice["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("organizer returned no text")
        self.observer.emit(
            "llm.finished",
            f"Organizer finished in {time.monotonic() - started:.1f}s",
            elapsed_seconds=round(time.monotonic() - started, 3),
            usage=result.get("usage", {}),
            finish_reason=choice.get("finish_reason"),
        )
        return content

    def _fetch(self, request):
        """One request under a wall-clock deadline, so a stalled stream cannot hang a run."""
        box: dict = {}
        request_started = time.monotonic()

        def call():
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    box["value"] = (
                        self._read_stream(response, request_started)
                        if self.stream
                        else json.load(response)
                    )
            except BaseException as exc:  # relayed to the caller, not swallowed
                box["error"] = exc

        worker = threading.Thread(target=copy_context().run, args=(call,), daemon=True)
        worker.start()
        worker.join(self.deadline_seconds)
        if worker.is_alive():
            self.observer.emit(
                "llm.failed", f"Organizer exceeded the {self.deadline_seconds}s deadline"
            )
            raise NetworkFailure(f"Organizer exceeded the {self.deadline_seconds}s deadline")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _read_stream(self, response, request_started=None):
        """Consume SSE without exposing hidden reasoning; require a terminal marker."""
        content, usage, finish = [], None, None
        started = time.monotonic() if request_started is None else request_started
        received = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if finish is None:
                    raise NetworkFailure("Organizer stream ended without finish reason")
                return {
                    "choices": [
                        {"message": {"content": "".join(content)}, "finish_reason": finish}
                    ],
                    "usage": usage or {},
                }
            try:
                chunk = json.loads(data)
            except (ValueError, UnicodeError):
                raise NetworkFailure("Invalid organizer stream event") from None
            if not isinstance(chunk, dict) or chunk.get("error"):
                raise NetworkFailure("Organizer stream reported an error")
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if not received and (delta.get("content") or delta.get("reasoning_content")):
                    received = True
                    self.observer.emit(
                        "llm.receiving",
                        "Organizer stream is generating",
                        first_event_seconds=round(time.monotonic() - started, 3),
                    )
                if delta.get("content"):
                    content.append(delta["content"])
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
        raise NetworkFailure("Organizer stream closed before completion")

    def repair(self, raw: str, error: str) -> str:
        return self.run(render_json_repair(raw, error))

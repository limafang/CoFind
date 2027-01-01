"""Run-scoped lifecycle logging shared by actions and model providers."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from uuid import uuid4

from .logging import NullObserver

trace_context = ContextVar("research_trace", default={})


@contextmanager
def action_scope(observer=None, action="run", **metadata):
    observer = observer or NullObserver()
    parent = trace_context.get()
    trace = {
        **parent,
        **metadata,
        "action": action,
        "action_id": uuid4().hex,
        "parent_action_id": parent.get("action_id"),
    }
    trace.setdefault("run_id", uuid4().hex)
    token = trace_context.set(trace)
    started = monotonic()
    try:
        observer.emit("action.started", f"{action} started")
        yield
    except Exception as exc:
        observer.emit(
            "action.failed",
            f"{action} failed",
            error_type=type(exc).__name__,
            elapsed_seconds=round(monotonic() - started, 3),
        )
        raise
    else:
        observer.emit(
            "action.finished", f"{action} finished", elapsed_seconds=round(monotonic() - started, 3)
        )
    finally:
        trace_context.reset(token)

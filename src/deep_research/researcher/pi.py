"""Pi-backed research component. The subprocess protocol is isolated in pi_backend."""

from .model import ModelResearcher
from .pi_backend import PiBackend
from pathlib import Path
import tempfile


class PiResearcher(ModelResearcher):
    def __init__(
        self,
        *,
        provider="deepseek",
        model="deepseek-v4-flash",
        thinking="medium",
        timeout_seconds=300,
        executable="pi",
        repairer=None,
        observer=None,
        session_file=None,
    ):
        # One researcher instance owns one conversation. Callers with a run directory
        # provide its artifact path; standalone instances get isolated saved sessions.
        if session_file is None:
            session_file = Path(tempfile.mkdtemp(prefix="deep-research-pi-")) / "research.jsonl"
        backend = PiBackend(
            provider,
            model,
            thinking,
            timeout_seconds,
            executable,
            observer,
            session_file=session_file,
        )
        super().__init__(backend, repairer, observer)

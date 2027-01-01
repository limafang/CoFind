"""Standalone, offline viewer for research and user-side experiment artifacts."""

from __future__ import annotations
import argparse
import json
from pathlib import Path


def build_log_viewer(directory: str | Path, output: str | Path | None = None) -> Path:
    directory = Path(directory)
    files = {}
    for name in (
        "events.jsonl",
        "user-trajectory.jsonl",
        "trajectory.jsonl",
        "summary.json",
        "run-config.json",
        "run-summary.json",
        "user-observations.jsonl",
        "user-belief.json",
        "model-calls.jsonl",
        "simulator-model-calls.private.jsonl",
        "graph.json",
        "simulator-private.json",
        "post-exposure-probe.json",
        "early-ask-control/simulator-private.json",
        "report.md",
        "findings.md",
    ):
        path = directory / name
        if path.exists():
            content = path.read_text(encoding="utf-8")
            if name.endswith(".jsonl"):
                files[name] = [json.loads(line) for line in content.splitlines() if line.strip()]
            elif name.endswith(".json"):
                files[name] = json.loads(content)
            else:
                files[name] = content
    if not files:
        raise ValueError("No supported log artifacts found")
    payload = (
        json.dumps({"name": directory.name, "files": files}, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    template = (Path(__file__).parent / "templates" / "log_viewer.html").read_text(encoding="utf-8")
    target = Path(output) if output else directory / "log-viewer.html"
    target.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(build_log_viewer(args.directory, args.output))


if __name__ == "__main__":
    main()

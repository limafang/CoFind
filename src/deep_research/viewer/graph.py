from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _normalize(graph: dict[str, Any]) -> dict[str, Any]:
    """Display v2 trajectories without modifying their original files."""
    if graph.get("schema_version") == 2:
        graph = json.loads(json.dumps(graph))
        old = graph.get("projection", {})
        root = "view-root"
        links = [
            {"concept_id": rid, "claim_id": cid, "role": "supports"}
            for cid, rid in old.get("assignment", {}).items()
        ]
        assigned = {link["claim_id"] for link in links}
        graph["projection"] = {
            "root_concept_id": root,
            "concepts": [
                {
                    "id": root,
                    "title": graph.get("query", "Research"),
                    "parent_id": None,
                    "takeaway": "",
                }
            ]
            + [
                {"id": r["id"], "title": r["label"], "parent_id": root, "takeaway": ""}
                for r in old.get("regions", [])
            ],
            "claim_links": links,
            "pending": [
                c["id"]
                for c in graph.get("corpus", {}).get("claims", [])
                if c["id"] not in assigned
            ],
            "mode": "plan",
            "user_context": "",
        }
        graph["schema_version"] = 3
    return graph


def render_viewer(events: list[dict[str, Any]]) -> str:
    snapshots = [
        {
            "label": e.get("label", f"Round {e.get('round', i + 1)}"),
            "graph": _normalize(e.get("graph", {})),
        }
        for i, e in enumerate(events)
    ]
    data = json.dumps(snapshots, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.replace("__SNAPSHOTS__", data)


def write_viewer(
    trajectory_path: str | Path,
    output_path: str | Path | None = None,
    final_graph: dict[str, Any] | None = None,
) -> Path:
    path = Path(trajectory_path)
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if final_graph is not None:
        events.append({"label": "User argument view", "graph": final_graph})
    destination = Path(output_path) if output_path else path.with_name("graph-viewer.html")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_viewer(events), encoding="utf-8")
    return destination


TEMPLATE = (Path(__file__).parent / "templates" / "graph.html").read_text(encoding="utf-8")

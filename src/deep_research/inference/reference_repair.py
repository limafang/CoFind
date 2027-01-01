"""One bounded repair of malformed references, never content or score optimization."""

from copy import deepcopy
import json
from .decision_views import position, validate_view
from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..prompts.output_examples import example


def invalid_parent_nodes(nodes):
    invalid = set()
    for start in range(len(nodes)):
        path, locations = [], {}
        current = start
        while current is not None:
            if current in locations:
                invalid.update(path[locations[current] :])
                break
            locations[current] = len(path)
            path.append(current)
            parent = nodes[current].get("parent")
            if parent is not None and not position(parent, len(nodes)):
                invalid.add(current)
                break
            current = parent
    return invalid


def repair_parent_references(model, graph):
    self_links = [
        i
        for i, node in enumerate(graph["concepts"])
        if type(node.get("parent")) is int and node["parent"] == i
    ]
    if self_links:
        graph = deepcopy(graph)
        for i in self_links:
            graph["concepts"][i]["parent"] = None
        if getattr(model, "observer", None):
            model.observer.emit(
                "plan_graph.self_parent.canonicalized",
                "Removed self-parent edges; concepts retained as roots",
                indices=self_links,
            )
    nodes = graph["concepts"]
    invalid = invalid_parent_nodes(nodes)
    if not invalid:
        return graph
    payload = {"concepts": nodes, "editable_indices": sorted(invalid)}
    prompt = (
        "Repair only invalid parent references in this concept forest. Do not change "
        "titles, order, valid parent edges or research content. Choose the intended "
        "parent from the supplied concept meanings; null is allowed for a root. "
        "Do not introduce a self-link or cycle. Return only a JSON object mapping "
        "editable zero-based index strings to integer parents or null. If the intended "
        "repair is unclear, return {} rather than inventing an organization.\n"
        + example(
            {"1": 0},
            "Toy input: only concept1 has an invalid parent; concept0 is a root. "
            "Only edit the actual editable_indices, not the example index.",
        )
        + json.dumps(payload, ensure_ascii=False)
    )
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.repair_parents",
        prompt_version="reference-repair.v1",
    ):
        patches = extract_json(model.run(prompt))
        if (
            not isinstance(patches, dict)
            or not patches
            or not set(patches) <= {str(i) for i in invalid}
        ):
            raise ValueError("parent repair must edit only invalid references")
        fixed = deepcopy(graph)
        for index, parent in patches.items():
            fixed["concepts"][int(index)]["parent"] = parent
        validate_view({"concepts": fixed["concepts"], "treatments": []}, [], max_concepts=None)
        return fixed


def repair_axis_references(model, raw, axes):
    rows = raw.get("issues", [])
    allowed = {a.id for a in axes}
    invalid = [i for i, row in enumerate(rows) if row.get("axis_id") not in allowed]
    if not invalid:
        return raw
    payload = {
        "axes": [{"id": a.id, "description": a.description} for a in axes],
        "issues": [
            {
                "index": i,
                "axis_id": rows[i].get("axis_id"),
                "topic": rows[i].get("topic"),
                "question": rows[i].get("question"),
            }
            for i in invalid
        ],
    }
    prompt = (
        "Resolve invalid axis references using ONLY semantically matching existing axes. "
        "This is reference repair, not permission to invent a new axis or force an "
        "unrelated question onto one. Return only a JSON object mapping every supplied "
        "issue index string to its exact existing axis ID, or null if no existing "
        "axis matches. Do not change any question, answer, state or score.\n"
        + example(
            {"0": "f01"},
            "Toy input: issue0 asks permission to upload, matching existing axis f01. "
            "Use actual existing axis IDs and issue indices.",
        )
        + json.dumps(payload, ensure_ascii=False)
    )
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.repair_axes",
        prompt_version="reference-repair.v1",
    ):
        patches = extract_json(model.run(prompt))
        if not isinstance(patches, dict) or set(patches) != {str(i) for i in invalid}:
            raise ValueError("axis repair must cover exactly the invalid references")
        if any(not isinstance(v, str) or v not in allowed for v in patches.values()):
            raise ValueError("axis repair has no valid existing semantic match")
        fixed = deepcopy(raw)
        for index, axis_id in patches.items():
            fixed["issues"][int(index)]["axis_id"] = axis_id
        return fixed

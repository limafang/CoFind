"""Sparse graph edits with original-index references and strict reconstruction."""

from copy import deepcopy
import json

PATCH_INSTRUCTION = """Update previous_graph locally. Return graph_patch instead of
the full graph: {"upsert":[{"index":0,"title":"...","parent":null}],
"remove":[],"append":[],"next_research":[...]}. All fields are optional.
Indices refer to the ORIGINAL concepts array; appended nodes have indices N,N+1,...
before removal. Upsert changes supplied title/parent fields of an existing node;
omitted fields stay unchanged. Append nodes require title,parent.
Explicitly reparent children of removed nodes; no dangling parents or cycles.
Omitted fields stay unchanged; {} is a valid unchanged graph. Preserve unaffected
structure, but revise any condition contradicted by actual answers or changed inputs.
Previous hypothetical values are not evidence; current values and actual answers win.
Review next_research for relevance even when keeping all concepts.
"""


def indexed_patch_instruction(previous):
    return (
        PATCH_INSTRUCTION
        + "\nExplicit original node indices (zero-based):\n"
        + json.dumps(
            [{"index": i, **node} for i, node in enumerate(previous["concepts"])],
            ensure_ascii=False,
        )
    )


def apply_patch_with_repair(model, previous, patch):
    """One auditable model correction; never guess an out-of-range node index."""
    try:
        return apply_graph_patch(previous, patch)
    except (ValueError, KeyError, TypeError) as exc:
        from ..utils.json import extract_json
        from ..utils.trace import action_scope

        prompt = (
            "Repair only the malformed graph patch below. Preserve intended content, "
            "conditions and next_research; do not add research or infer user facts. "
            "Map edits to the intended original nodes using their titles. "
            "Return a bare valid patch JSON. If the target is ambiguous, do not guess.\n"
            + indexed_patch_instruction(previous)
            + "\nOriginal graph:\n"
            + json.dumps(previous, ensure_ascii=False)
            + "\nInvalid patch:\n"
            + json.dumps(patch, ensure_ascii=False)
            + "\nValidation error: "
            + str(exc)
        )
        with action_scope(getattr(model, "observer", None), "plan_graph.patch_repair"):
            corrected = extract_json(model.run(prompt))
        return apply_graph_patch(previous, corrected.get("graph_patch", corrected))


def apply_graph_patch(previous, patch):
    if not isinstance(patch, dict) or set(patch) - {"upsert", "remove", "append", "next_research"}:
        raise ValueError("invalid graph patch fields")
    nodes = deepcopy(previous["concepts"])
    removed = patch.get("remove", [])
    if (
        not isinstance(removed, list)
        or any(type(i) is not int or not 0 <= i < len(nodes) for i in removed)
        or len(removed) != len(set(removed))
    ):
        raise ValueError("invalid removed indices")
    seen = set()
    for row in patch.get("upsert", []):
        if "index" not in row or not set(row) <= {"index", "title", "parent"} or len(row) < 2:
            raise ValueError("upsert requires index and title or parent")
        i = row["index"]
        if type(i) is not int or not 0 <= i < len(nodes) or i in seen or i in removed:
            raise ValueError("invalid/conflicting upsert index")
        seen.add(i)
        nodes[i].update({k: deepcopy(row[k]) for k in ("title", "parent") if k in row})
    nodes.extend(deepcopy(patch.get("append", [])))
    mapping = {i: j for j, i in enumerate(i for i in range(len(nodes)) if i not in removed)}
    result = []
    for i, node in enumerate(nodes):
        if i in removed:
            continue
        if set(node) != {"title", "parent"}:
            raise ValueError("graph nodes require title,parent")
        parent = node["parent"]
        if parent is not None:
            if type(parent) is not int or parent not in mapping:
                raise ValueError("dangling parent; explicit reparent required")
            node["parent"] = mapping[parent]
        result.append(node)
    return {
        "concepts": result,
        "next_research": deepcopy(patch.get("next_research", previous["next_research"])),
    }

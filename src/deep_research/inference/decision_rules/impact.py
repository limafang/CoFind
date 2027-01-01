from pathlib import Path
import json
from ...utils.trace import action_scope
from .solver import run, agg

PROMPT = Path(__file__).with_suffix(".md").read_text()
WEIGHT = {"gate": 1.0, "tradeoff": 0.45, "detail": 0.15}


def classify(model, ds, fs):
    if not ds:
        return {}
    desc = {f["id"]: f["description"] for f in fs}
    payload = dict(
        query=model.query,
        decisions=[
            dict(
                decision_index=j,
                name=d["name"],
                actions=d["actions"],
                factor_descriptions=[desc[i] for i in d["depends_on"]],
            )
            for j, d in enumerate(ds)
        ],
    )
    with action_scope(
        getattr(model.model, "observer", None),
        "plan_graph.impact",
        prompt_version="impact.indexed.v1",
    ):
        response = model.model.run(PROMPT + "\n" + json.dumps(payload, ensure_ascii=False))
    return align(response, ds)


def align(response, ds):
    from ...utils.json import extract_json

    try:
        labels = extract_json(response)
    except (ValueError, TypeError):
        labels = {}
    if not isinstance(labels, dict):
        labels = {}
    return {
        d["id"]: v if isinstance(v, str) and v in WEIGHT else "fallback"
        for j, d in enumerate(ds)
        for v in [labels.get(str(j))]
    }


def choose(model, raw, fs, cap, tags, threshold):
    desc = {f["id"]: f["description"] for f in fs}
    ds = raw["normalized_rules"]["decisions"]
    tags = {d["id"]: tags[d["id"]] for d in ds}
    w = {k: WEIGHT.get(t, 0.45) for k, t in tags.items()}
    Q = [
        dict(
            axis_id=q["factor_id"],
            status=q["status"],
            rho=q["rho"],
            per_decision_delta=q["delta_by_decision"],
            cooldown_blocked=q["cooldown_blocked"],
        )
        for q in raw["factor_scores"]
    ]
    data = dict(question_scores=Q, rule_table=raw["normalized_rules"], rule_voi=raw)
    ids, di, pretty, ranking, units = run("", 0, data, fs, cap, w, True, True, tau=threshold)
    for r in di:
        r["tag"] = tags[r["id"]]
    raw["selection_audit"] = dict(
        joint_gain=data["joint_gain"],
        net_gain=data.get("net_gain", 0.0),
        max_single_ask=data.get("max_single_ask", 0.0),
        threshold=threshold,
        tags=tags,
        weights=w,
        groups=pretty,
        pairs=di,
        units={"+".join(u): units[u] for u in ranking},
        chosen=ids,
        weighted_single={
            q["axis_id"]: q["rho"]
            * agg(w[k] * delta for k, delta in q["per_decision_delta"].items())
            for q in Q
        },
    )
    gains = {i: max((units[u] for u in ranking if i in u), default=0.0) for i in desc}
    for group in pretty.split():
        for i in group.split("+"):
            gains[i] = raw["selection_audit"]["units"][group]
    return ids, gains

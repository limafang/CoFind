"""Plan/persona conditional graphs and one shared decision comparison.

Experimental component: free trees are not compared by names or edit distance.
A single call aligns their material roles and concrete exploration choices, and
proposes answer partitions. Arithmetic remains deterministic and auditable.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from ..belief.persona import render_personas
from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..prompts.plan_graph import (
    render_particle_graph_prompt,
    render_comparison_prompt,
    render_actual_graph_prompt,
    COMPARE_PROMPT_VERSION,
)
from .decision_views import validate_catalog, validate_view, score_views
from .reference_repair import repair_parent_references, repair_axis_references


def graph_batch(
    model,
    query,
    plan,
    belief,
    samples,
    *,
    context="",
    history=(),
    workers=4,
    user_factors=False,
    cache=None,
    efficient=False,
    previous_bundle=None,
    previous_plan=None,
):
    import json, hashlib
    from copy import deepcopy

    if user_factors:
        # Lossless direct rendering: no persona-generating model call or sample ID.
        definitions = [
            {k: v for k, v in axis.items() if k != "rho"}
            for axis in belief.estimation_parameters()["axes"]
        ]
        personas = [
            json.dumps(
                {
                    "hypothetical_user_factors": sample.preferences,
                    "factor_definitions": definitions,
                    "public_context": context,
                    "actual_answers": list(history),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for sample in samples
        ]
    else:
        personas = render_personas(
            model, belief.estimation_parameters(), samples, background=context, observations=history
        )
    prompts = [
        render_particle_graph_prompt(query, plan, person, history, user_factors=user_factors)
        for person in personas
    ]
    if efficient and user_factors:
        from ..prompts.user_factors import GRAPH
        from .graph_patch import PATCH_INSTRUCTION, indexed_patch_instruction

        common = {
            "query": query,
            "plan": plan,
            "factor_definitions": definitions,
            "public_context": context,
            "actual_answers": list(history),
        }
        if previous_plan is not None:
            common["previous_plan"] = previous_plan
        prefix = (
            GRAPH + "\nCommon input:\n" + json.dumps(common, ensure_ascii=False, sort_keys=True)
        )
        previous_bundle = previous_bundle or {}
        prompts = []
        for sample in samples:
            prior_graph = previous_bundle.get("graphs", {}).get(sample.id)
            tail = {"hypothetical_user_factors": sample.preferences}
            if prior_graph is not None:
                old_person = previous_bundle.get("personas", {}).get(sample.id)
                if isinstance(old_person, str):
                    old_person = json.loads(old_person)
                # Remove only byte/value-identical shared fields; preserve changed
                # definitions and old answers needed to interpret the prior graph.
                if isinstance(old_person, dict):
                    shared = {
                        "factor_definitions": definitions,
                        "public_context": context,
                        "actual_answers": list(history),
                    }
                    old_person = {
                        k: v for k, v in old_person.items() if k not in shared or v != shared[k]
                    }
                tail.update(previous_graph=prior_graph, previous_state=old_person)
                prompt = prefix + "\n" + indexed_patch_instruction(prior_graph)
            else:
                prompt = prefix
            prompts.append(
                prompt + "\nState input:\n" + json.dumps(tail, ensure_ascii=False, sort_keys=True)
            )
    keys = [hashlib.sha256(prompt.encode()).hexdigest() for prompt in prompts]
    previous_by_key = {
        key: (previous_bundle or {}).get("graphs", {}).get(sample.id)
        for key, sample in zip(keys, samples)
    }
    prior = cache if cache is not None else {}
    missing = {key: prompt for key, prompt in zip(keys, prompts) if key not in prior}

    def draw(key, prompt):
        with action_scope(
            getattr(model, "observer", None),
            "plan_graph.draw",
            prompt_version="plan-graph.direct-factors.v2"
            if user_factors
            else "plan-graph.v4-forest",
        ):
            graph = extract_json(model.run(prompt))
            if efficient and previous_by_key[key] is not None:
                from .graph_patch import apply_patch_with_repair

                # Accept the same patch either directly or under graph_patch;
                # apply_graph_patch rejects unrelated fields in both forms.
                graph = apply_patch_with_repair(
                    model, previous_by_key[key], graph.get("graph_patch", graph)
                )
            graph = repair_parent_references(model, graph)
            validate_view({"concepts": graph["concepts"], "treatments": []}, [], max_concepts=None)
            future = graph.get("next_research")
            if (
                not isinstance(future, list)
                or len(future) > 3
                or any(not isinstance(x, str) or not x.strip() for x in future)
            ):
                raise ValueError("next_research needs up to three nonempty strings")
            return key, graph

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(copy_context().run, draw, key, prompt) for key, prompt in missing.items()
        ]
        errors = []
        for future in as_completed(futures):
            try:
                key, graph = future.result()
                prior[key] = graph
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
    return {
        "personas": dict(zip((s.id for s in samples), personas)),
        "graphs": {sample.id: deepcopy(prior[key]) for sample, key in zip(samples, keys)},
        "cache": {
            "state_count": len(samples),
            "unique_inputs": len(set(keys)),
            "model_draw_calls": len(missing),
            "reused_states": len(samples) - len(missing),
            "policy": "exact full graph prompt identity; weights/IDs do not affect conditional graphs",
        },
    }


def decode_comparison(raw, bundle, samples, axes, *, catalog=None):
    """Only program binds sample order/IDs; never infer a missing table entry."""
    rows = raw.get("issues")
    if not isinstance(rows, list) or len(rows) > 3:
        raise ValueError("comparison needs up to three issues")
    fields = ("topic", "axis_id", "question", "answers", "future_options")
    issues = [
        {**{k: r[k] for k in fields}, **({"axis_ids": r["axis_ids"]} if "axis_ids" in r else {})}
        for r in rows
    ]
    if catalog is not None and issues != catalog:
        raise ValueError("fixed comparison catalog changed")
    if issues:
        validate_catalog({"issues": issues}, {a.id for a in axes})
    views = {
        s.id: {"concepts": bundle["graphs"][s.id]["concepts"], "treatments": []} for s in samples
    }
    for k, row in enumerate(rows):
        records = row.get("states", [])
        if (
            len(records) != len(samples)
            or any(type(r.get("sample")) is not int for r in records)
            or {r["sample"] for r in records} != set(range(len(samples)))
        ):
            raise ValueError("comparison needs exactly one state record per input sample")
        for record in records:
            sample = samples[record["sample"]]
            views[sample.id]["treatments"].append(
                {
                    "issue": k,
                    "role": record["role"],
                    "future": record["future"],
                    "answer": record["answer"],
                    "reason": "Shared comparison of recorded free graph and next_research",
                }
            )
    return issues, views


def compare_graphs(
    model,
    bundle,
    belief,
    samples,
    *,
    query="",
    history=(),
    catalog=None,
    cost=0.02,
    live_context=None,
    user_factors=False,
    factor_status=None,
    compact=False,
    multi_factor_questions=False,
):
    payload = {
        "query": query,
        "history": list(history),
        "axes": belief.estimation_parameters()["axes"],
        "states": [
            {
                "sample": i,
                "weight": s.weight,
                "persona": bundle["personas"][s.id],
                "graph": bundle["graphs"][s.id],
            }
            for i, s in enumerate(samples)
        ],
    }
    if compact and user_factors:
        import json

        records = [json.loads(bundle["personas"][s.id]) for s in samples]
        common = records[0]
        if any(
            any(
                p[k] != common[k]
                for k in ("factor_definitions", "public_context", "actual_answers")
            )
            for p in records
        ):
            raise ValueError("cannot deduplicate differing graph contexts")
        payload["public_context"] = common["public_context"]
        payload["factor_definitions"] = common["factor_definitions"]
        payload["actual_answers"] = common["actual_answers"]
        for row, person in zip(payload["states"], records):
            del row["persona"]
            row["hypothetical_user_factors"] = person["hypothetical_user_factors"]
    if factor_status is not None:
        payload["factor_status"] = factor_status
    if live_context is not None:
        payload["research_context"] = {"plan": live_context.get("plan")}
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.compare",
        prompt_version=COMPARE_PROMPT_VERSION,
    ):
        prompt = render_comparison_prompt(payload, len(samples), catalog, user_factors=user_factors)
        if multi_factor_questions:
            prompt += MULTI_FACTOR_INSTRUCTION
        raw = extract_json(model.run(prompt))
    # A fixed catalog must never be relabeled by a repair.
    if catalog is None:
        raw = repair_axis_references(model, raw, belief.axes)
    from .factor_status import filter_deferred

    filtered, excluded = filter_deferred(raw, factor_status)
    issues, views = decode_comparison(filtered, bundle, samples, belief.axes, catalog=catalog)
    if issues:
        result = score_views(
            views,
            {s.id: s.weight for s in samples},
            issues,
            {a.id: a.rho for a in belief.axes},
            cost=cost,
            max_concepts=None,
        )
    else:
        result = {
            "action": "research",
            "prior_dispersion": None,
            "question_scores": [],
            "selected_issue": None,
            "reason": "No candidate decision; dispersion unmeasured, not zero or converged",
        }
    result.update(
        catalog=issues,
        views=views,
        raw_comparison=raw,
        excluded_unaskable=excluded,
        proxy="equal-weight role/future categorical distance, not full graph distance",
    )
    return result


def update_actual_graph(
    model,
    query,
    plan,
    belief,
    *,
    context="",
    previous_graph=None,
    previous_plan=None,
    incremental=False,
):
    payload = {
        "query": query,
        "public_context": context,
        "plan": plan,
        "belief": belief.estimation_parameters(),
        "constraints": getattr(belief, "constraints", []),
        "observed_answers": [
            {"question": o["question"], "answer": o["text"]}
            for o in belief.observations
            if o.get("kind") == "answer"
        ],
        "round_start_graph": previous_graph,
        "round_start_plan": previous_plan,
    }
    with action_scope(
        getattr(model, "observer", None),
        "plan_graph.update",
        prompt_version="plan-graph.actual.v3-executable-research",
    ):
        prompt = render_actual_graph_prompt(payload)
        if incremental and previous_graph is not None:
            from .graph_patch import PATCH_INSTRUCTION, indexed_patch_instruction

            prompt += (
                "\n"
                + indexed_patch_instruction(previous_graph)
                + '\nprevious_graph is round_start_graph. Return {"graph_patch":{...},"world_change":{"changed":true,"reason":"..."}}. Compare the reconstructed final graph to round_start_graph, not an intermediate graph.'
            )
        response = model.run(prompt)
        for attempt in range(3):
            try:
                raw = extract_json(response, observer=getattr(model, "observer", None))
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                from ..prompts.repair import render_json_repair

                with action_scope(
                    getattr(model, "observer", None),
                    "plan_graph.json_repair",
                    prompt_version="plan-graph.json-repair.v1",
                ):
                    response = model.run(render_json_repair(response, str(exc)))
    if incremental and previous_graph is not None:
        from .graph_patch import apply_patch_with_repair

        if "graph_patch" in raw:
            shared = apply_patch_with_repair(model, previous_graph, raw["graph_patch"])
        elif "shared_graph" in raw:
            # A complete graph is an alternate envelope, not a reason to add a call.
            shared = raw["shared_graph"]
        else:
            raise ValueError("actual graph response needs graph_patch or shared_graph")
    else:
        shared = raw["shared_graph"]
    validate_view(
        {"concepts": shared["concepts"], "treatments": []},
        [],
        max_concepts=None,
        require_single_root=True,
    )
    future = shared.get("next_research")
    if (
        not isinstance(future, list)
        or len(future) > 3
        or any(not isinstance(x, str) or not x.strip() for x in future)
    ):
        raise ValueError("actual graph needs up to three concrete next_research strings")
    world = raw["world_change"]
    if (
        type(world.get("changed")) is not bool
        or not isinstance(world.get("reason"), str)
        or not world["reason"].strip()
    ):
        raise ValueError("world change needs a boolean and reason")
    if previous_graph is None:
        world["changed"] = True
    return {"shared_graph": shared, "world_change": world}


MULTI_FACTOR_INSTRUCTION = """
本次允许一个候选问题覆盖多个相关因素：额外返回 axis_ids（包含 axis_id，均为现有待澄清因素）。
围绕同一个实际决定自然提问，例如了解某笔资金用途、最早使用时间与大致占比；不要拼接无关调查。
从当前实际用户状态、真实回答历史和仍需要澄清的问题出发生成候选；允许 Q1 覆盖 A/B/C/D，Q2 覆盖 A/B/C，覆盖集合可以重叠。
axis_id 是该问题的主要澄清目标，不为提高分数选择更高 rho 的因素。answers 描述整个候选问题的可能回答，允许部分回答、范围或不确定；states.answer 仍沿用原机制。
收益只按这个问题消除的整体图分歧计算一次，不把各因素收益相加；沿用每次提问固定成本，不按覆盖因素数累加成本，也不构造各因素回答概率的联合模型。
不要因为某问题是早期提出就遗漏它：结合当前计划和已出现的图分歧，优先考虑仍阻塞多个后续决定的条件。
没有实质图分歧不提问，不为了凑多个因素重复询问已经明确的事实。最多两个候选问题。
先依据当前用户真实状态和历史，辨认尚未解决且会改变后续研究适用范围的条件；不能让当前已搜索的地区、产品或时间解释成为默认用户条件。
对同一候选中的相关因素，可以用自然的短分句/编号小问分别询问、允许逐项回答。不要强行压成“简单且A且B / 复杂且C且D”的捆绑选项；这些属性可以独立变化。
axis_ids 仅列实际措辞明确询问的因素。问“账户简单还是复杂”不等于问清所在地/税务辖区；不能用宽泛标签冒充具体覆盖。
用户说需查账、查合同或和他人确认时，不要换一种表述继续索取同一未知事实；转向仍可回答且会改变研究的条件，保留该分支的条件性。只有新用户信息使其可回答才重开。
提问不得预先断言尚未确认的投资期限、用途、资格或偏好，也不要要求用户判断应由研究者查证的外部比较结果。
"""

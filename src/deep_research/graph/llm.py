"""LLM projection component. E judgments and view builds share this boundary."""

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from .base import BaseProjector, ProjectionResult, ProjectionJudgment, StructureInduction
from .projection import Projection
from .structure import BACKGROUND
from ..inference.types import Question
from ..belief.render import render_sample, render_samples
from ..utils.json import extract_json
from ..utils.text import stable_id
from ..utils.trace import action_scope
from ..prompts.graph import render_projection_prompt, STRUCTURE_PROMPT, QUESTIONS_PROMPT
from ..prompts.user import EXPECTATION_PROMPT, render_user_action
from ..prompts.repair import render_projection_repair
from ..prompts.graph import RESEARCH_STATE_INSTRUCTION, RESEARCH_STRUCTURE_PROMPT
from ..inference.research_state import PURPOSES, NEXT_ACTIONS


def _question_answers(value, ids):
    """Accept either sample->label or label->sample list, without guessing membership."""
    if isinstance(value, list):
        if isinstance(ids, set) or len(value) != len(ids):
            return None
        return (
            dict(zip(ids, value)) if all(isinstance(v, str) and v.strip() for v in value) else None
        )
    ids = set(ids)
    if not isinstance(value, dict):
        return None
    if set(value) == ids and all(isinstance(v, str) and v.strip() for v in value.values()):
        return value
    answers = {}
    for label, members in value.items():
        if not isinstance(label, str) or not label.strip():
            return None
        if isinstance(members, str):
            members = [s.strip() for s in members.split(",")]
        if not isinstance(members, list):
            return None
        for sid in members:
            if not isinstance(sid, str) or sid not in ids or sid in answers:
                return None
            answers[sid] = label
    return answers if set(answers) == ids else None


class LLMProjector(BaseProjector):
    def __init__(
        self,
        model,
        *,
        structural_repeats: int = 1,
        structural_workers: int = 1,
        research_state: bool = False,
    ):
        if (
            isinstance(structural_repeats, bool)
            or not isinstance(structural_repeats, int)
            or structural_repeats < 1
        ):
            raise ValueError("structural_repeats must be a positive integer")
        if (
            isinstance(structural_workers, bool)
            or not isinstance(structural_workers, int)
            or structural_workers < 1
        ):
            raise ValueError("structural_workers must be a positive integer")
        self.structural_workers = structural_workers
        self.model = model
        self.structural_repeats = structural_repeats
        self.research_state = research_state

    def judge(self, belief, claims, samples, projection=None):
        data = {
            "belief": belief.preference_context(),
            "samples": [asdict(p) for p in samples],
            "claims": claims,
            "projection": projection or {},
        }
        # Keep the legacy action name and exact prompt for experiment comparability.
        with action_scope(getattr(self.model, "observer", None), "user.expectation"):
            response = extract_json(
                self.model.run(render_user_action("expectation", EXPECTATION_PROMPT, data))
            )
        if set(response["votes"]) != {c["id"] for c in claims} or len(response["questions"]) > 3:
            raise ValueError("incomplete E-step votes or too many questions")
        return ProjectionJudgment(response["votes"], [Question(**q) for q in response["questions"]])

    def induce(self, belief, claims, samples, projection=None, query="") -> StructureInduction:
        """One structural judgment per sample, each conditioned on that sample rendered as text.

        One call per sample: when several judgments share a call the model emits constants, and
        the structural channels are the ones that carry the signal (relevance flips).

        Nodes are addressed by position, never by concept ID. The model used to reproduce a
        16-character hash for every node and every claim on every call -- thousands of exact
        copies per run, each one a chance to fail the whole round.
        """
        projection = projection or {}
        nodes = [c for c in projection.get("concepts", []) if c.get("parent_id") is not None]
        if not nodes:
            raise ValueError("structural induction needs a concept set with at least one branch")
        node_ids = [c["id"] for c in nodes]
        positions = [str(i) for i in range(len(nodes))]
        aliases = {f"claim_{i}": c["id"] for i, c in enumerate(claims, 1)}
        statements = {f"claim_{i}": c["statement"] for i, c in enumerate(claims, 1)}
        node_block = "\n".join(
            f"[{i}] {c['title']}\t(上级: {_parent_title(c, projection)})"
            for i, c in enumerate(nodes)
        )
        claim_block = "\n".join(f"{cid}\t{text}" for cid, text in statements.items())

        structures, roles, labels_by_sample = {}, {}, {}
        purposes, next_actions = {}, {}
        state_draws = {}
        jobs = []
        for sample in samples:
            template = RESEARCH_STRUCTURE_PROMPT if self.research_state else STRUCTURE_PROMPT
            prompt = template.format(
                query=query,
                state=render_sample(belief.axes, sample),
                nodes=node_block,
                claims=claim_block,
                n=len(claims),
            )
            for repeat in range(self.structural_repeats):
                jobs.append(
                    (prompt, sample.id, repeat, query + "\n" + render_sample(belief.axes, sample))
                )

        def run_draw(job):
            prompt, sample_id, repeat, state_context = job
            with action_scope(
                getattr(self.model, "observer", None),
                "user.structure.draw",
                sample_id=sample_id,
                structural_repeat=repeat,
            ):
                return self._structural_call(
                    prompt,
                    sample_id,
                    len(nodes),
                    statements,
                    node_block,
                    state_context=state_context,
                )

        # Each task gets its own context. Collect in submission order so completion order
        # never changes majority tie-breaking or the sample-to-result correspondence.
        if self.structural_workers == 1:
            results = [run_draw(job) for job in jobs]
        else:
            with ThreadPoolExecutor(max_workers=self.structural_workers) as pool:
                futures = [pool.submit(copy_context().run, run_draw, job) for job in jobs]
                try:
                    results = [future.result() for future in futures]
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        for index, sample in enumerate(samples):
            draws = results[index * self.structural_repeats : (index + 1) * self.structural_repeats]
            # The judgment is not deterministic: identical exclusion wording has produced 35/58
            # and 0/58 background on different draws. Majority vote over independent draws.
            mapping = _majority_mapping(draws, statements)
            structures[sample.id] = {
                aliases[claim]: BACKGROUND if target == BACKGROUND else node_ids[int(target)]
                for claim, target in mapping.items()
            }
            roles[sample.id] = {
                node_ids[int(node)]: role
                for node, role in _majority_roles(draws, positions).items()
            }
            labels = _majority_labels(draws, positions)
            if labels:
                labels_by_sample[sample.id] = {
                    node_ids[int(node)]: label for node, label in labels.items()
                }
            if self.research_state:
                for field, target in (("purposes", purposes), ("next_actions", next_actions)):
                    target[sample.id] = {
                        node_ids[int(node)]: _majority_field(draws, field, node)
                        for node in positions
                    }
                state_draws[sample.id] = [
                    {
                        "mapping": {
                            aliases[c]: BACKGROUND if n == BACKGROUND else node_ids[int(n)]
                            for c, n in draw["mapping"].items()
                        },
                        **{
                            field: {node_ids[int(n)]: v for n, v in draw[field].items()}
                            for field in ("purposes", "next_actions")
                        },
                    }
                    for draw in draws
                ]

        summaries = ""
        if self.research_state:
            import json

            summaries = json.dumps(
                {
                    s.id: {
                        "weight": s.weight,
                        "branches": {
                            str(i): {
                                "purpose": purposes[s.id][cid],
                                "next": next_actions[s.id][cid],
                            }
                            for i, cid in enumerate(node_ids)
                        },
                        "mapping": {
                            alias: (
                                str(node_ids.index(structures[s.id][cid]))
                                if structures[s.id][cid] != BACKGROUND
                                else BACKGROUND
                            )
                            for alias, cid in aliases.items()
                        },
                    }
                    for s in samples
                },
                ensure_ascii=False,
            )
            summaries = (
                "\n公共分支：\n" + node_block + "\n条件化研究状态（不是实际回答）：\n" + summaries
            )
        questions = self._induce_questions(belief, samples, query, summaries)
        return StructureInduction(
            structures, roles, labels_by_sample, questions, purposes, next_actions, state_draws
        )

    def _structural_call(
        self, prompt, sample_id, node_count, statements, node_block, *, state_context=None
    ):
        """One sample's structural judgment, complete.

        The mapping covers every claim, and asking for all of them at once is where this call
        fails: on a 122-claim corpus a live model dropped exactly one claim, and re-emitting the
        whole mapping dropped it again. So a request that comes back merely incomplete is
        finished by asking for the missing claims alone -- the request shrinks instead of
        repeating, and one lost claim no longer costs the round its convergence observation.
        """
        positions = [str(i) for i in range(node_count)]
        claim_ids = set(statements)
        data = _expand_branches(self._structure_json(prompt, "user.structure", {}), positions)
        draw, problems, partial = _normalise_structure(
            data, claim_ids, positions, self.research_state
        )
        if not problems:
            return draw
        last = "; ".join(problems)

        if claim_ids - set(partial):
            for _ in range(3):
                missing = sorted(claim_ids - set(partial))
                if not missing:
                    break
                top_up = self._structure_json(
                    _render_top_up(statements, missing, node_count, node_block),
                    "user.structure.topup",
                    {},
                )
                data = {
                    **data,
                    "mapping": {**(data.get("mapping") or {}), **(top_up.get("mapping") or {})},
                }
                draw, problems, partial = _normalise_structure(
                    data, claim_ids, positions, self.research_state
                )
                if not problems:
                    return draw
                last = "; ".join(problems)

        # Repair node labels independently: never re-emit all claims for one bad purpose.
        fields = {"roles": ("primary", "supporting", "not_needed")}
        if self.research_state:
            fields.update(purposes=PURPOSES, next_actions=NEXT_ACTIONS)
        missing_fields = {}
        for field, allowed in fields.items():
            raw = data.get(field)
            if isinstance(raw, list):
                raw = dict(zip(positions, raw)) if len(raw) == len(positions) else {}
            valid = {
                str(k): v
                for k, v in (raw.items() if isinstance(raw, dict) else [])
                if str(k) in positions and isinstance(v, str) and v in allowed
            }
            absent = [key for key in positions if key not in valid]
            if absent:
                data[field] = valid
                missing_fields[field] = {"nodes": absent, "allowed": allowed}
        if missing_fields and set(partial) == claim_ids:
            repair = self._structure_json(
                _render_field_repair(
                    state_context if state_context is not None else prompt.split("现有论证节点")[0],
                    node_block,
                    statements,
                    partial,
                    missing_fields,
                ),
                "user.structure.fields",
                {},
            )
            for field, spec in missing_fields.items():
                values = repair.get(field)
                if isinstance(values, dict):
                    data[field].update({key: values[key] for key in spec["nodes"] if key in values})
            data["mapping"] = partial
            draw, problems, _ = _normalise_structure(
                data, claim_ids, positions, self.research_state
            )
            if not problems:
                return draw
            raise ValueError(
                f"structural induction failed for sample {sample_id}: {'; '.join(problems)}"
            )

        # Other errors get one corrected full answer.
        draw, problems, _ = _normalise_structure(
            self._structure_json(
                prompt + f"\n\n上一次返回违反了以下要求，请修正后重新返回完整 JSON：\n{last}",
                "user.structure",
                {},
            ),
            claim_ids,
            positions,
            self.research_state,
        )
        if not problems:
            return draw
        raise ValueError(
            f"structural induction failed for sample {sample_id}: {'; '.join(problems)}"
        )

    def _structure_json(self, prompt, action, fallback):
        """A response with no JSON object is an attempt that failed, not a round that failed.

        Letting `extract_json` raise here aborted the whole induction, which cost the round its
        convergence observation -- the one thing a long run exists to collect. An empty result
        instead flows into the same recovery path as an incomplete one.
        """
        with action_scope(getattr(self.model, "observer", None), action):
            raw = self.model.run(prompt)
        try:
            return extract_json(raw)
        except ValueError:
            self.observer_note("structure response contained no JSON object")
            return fallback

    def observer_note(self, message):
        observer = getattr(self.model, "observer", None)
        if observer is not None:
            observer.emit("user.structure.unparsed", message)

    def _induce_questions(self, belief, samples, query, summaries=""):
        if not samples:
            return []
        axis_block = "\n".join(
            f"- {a.id}\t{a.description}（-2 = {a.low}；+2 = {a.high}）" for a in belief.axes
        )
        prompt = QUESTIONS_PROMPT.format(
            query=query,
            axes=axis_block,
            samples=render_samples(belief.axes, samples),
            k=len(samples),
        )
        if summaries:
            import json

            actual_answers = [o for o in belief.observations if o.get("kind") == "answer"][-6:]
            prompt += "\n已有用户回答（不要当作新的观测重复计入）：\n" + json.dumps(
                actual_answers, ensure_ascii=False
            )
            prompt += summaries + (
                "\n优先问会改变上述材料作用或后续探索的未决用户条件。"
                "用具体取舍和后果表述问题，不要只抽象地问更接近哪一端。"
                "若用户已明确回答，或刚表示同一问题无法决定且没有新的解释，不要换个措辞重复提问。"
                "同一答案含义必须使用完全相同的标签；答案标签应描述偏好，不能描述样本编号。"
                "这些是假设状态的预测回答，不是用户观测。cost 不要输出，程序统一设定。"
            )
        with action_scope(getattr(self.model, "observer", None), "user.questions"):
            data = extract_json(self.model.run(prompt))
        ids = [s.id for s in samples]
        items = (data.get("questions") or [])[:3]
        if items and any(_question_answers(item.get("answers"), ids) is None for item in items):
            import json

            correction = (
                prompt
                + "\n上次输出的答案划分不完整：\n"
                + json.dumps(data, ensure_ascii=False)
                + f"\n请修正并重新输出完整 JSON。每个 answers 数组必须恰好有 {len(ids)} 项，"
                + "按以下状态顺序逐个填标签（可以重复），不要输出编号："
                + ", ".join(ids)
            )
            with action_scope(getattr(self.model, "observer", None), "user.questions.repair"):
                data = extract_json(self.model.run(correction))
        questions = []
        for item in (data.get("questions") or [])[:3]:
            answers = _question_answers(item.get("answers"), ids)
            if answers is None:
                observer = getattr(self.model, "observer", None)
                if observer:
                    observer.emit(
                        "user.question.rejected",
                        "Question has an invalid answer partition",
                        axis_id=item.get("axis_id"),
                    )
                continue
            item = {**item, "answers": answers}
            if self.research_state:
                item = {**item, "cost": 0.02}
            questions.append(Question(**item))
        return questions

    def project(self, graph, user_context=""):
        return _project(graph, self.model, user_context)


def _project(graph, planner, user_context="") -> ProjectionResult:
    observer = getattr(planner, "observer", None)
    aliases = {f"claim_{i}": cid for i, cid in enumerate(graph.claims, 1)}
    reverse = {cid: alias for alias, cid in aliases.items()}
    compact = graph.compact_corpus()
    for claim in compact["claims"]:
        claim["id"] = reverse[claim["id"]]
    supplied = graph.projection.to_dict().get("concepts", [])
    prompt = render_projection_prompt(graph, user_context, compact)
    request = prompt
    for attempt in range(2):
        raw = planner.run(request)
        resolved = None
        try:
            resolved = _resolve_projection(extract_json(raw), supplied, aliases)
            resolved.update(user_context=user_context, mode="argument")
            candidate = _validate_projection(resolved, set(graph.claims))
            return ProjectionResult(candidate)
        except (ValueError, TypeError, KeyError) as exc:
            if attempt:
                if resolved is None:
                    raise
                # A malformed model response should not discard a usable corpus.
                # Keep the model's concept tree when possible, remove only invalid
                # links, and recompute pending so the resulting projection remains
                # structurally valid and auditable.
                try:
                    repaired = dict(resolved)
                    concepts = repaired.get("concepts", [])
                    concept_ids = {
                        str(item.get("id")) for item in concepts if isinstance(item, dict)
                    }
                    claim_ids = set(graph.claims)
                    links = [
                        item
                        for item in repaired.get("claim_links", [])
                        if isinstance(item, dict)
                        and str(item.get("concept_id")) in concept_ids
                        and str(item.get("claim_id")) in claim_ids
                        and item.get("role", "supports") in {"supports", "qualifies", "contradicts"}
                    ]
                    assigned = {str(item["claim_id"]) for item in links}
                    repaired["claim_links"] = links
                    repaired["pending"] = [cid for cid in graph.claims if cid not in assigned]
                    candidate = _validate_projection(repaired, claim_ids)
                    if observer:
                        observer.emit(
                            "projection.sanitized",
                            f"Dropped invalid projection links after repair: {exc}",
                        )
                    return ProjectionResult(candidate, "degraded", [f"projection sanitized: {exc}"])
                except (ValueError, TypeError, KeyError):
                    raise
            if observer:
                observer.emit("projection.repair", f"Repairing argument structure: {exc}")
            request = render_projection_repair(prompt, exc, raw)


def _position(value, count, field):
    """Read a 0-based position from a projection response and return it as an int."""
    index = value
    if isinstance(index, str) and index.strip().isdigit():
        index = int(index.strip())
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count:
        raise ValueError(f"{field} must be a position in the concepts array; received {value!r}")
    return index


def _resolve_projection(value, supplied, aliases):
    """Turn the model's position-based response into the internal projection shape.

    The model never writes an identifier: it continues a supplied concept by its position
    (`ref`) and names a new one by title alone. The system owns identity, so a new concept
    gets a content-derived ID and the same title lands on the same node in every round. That
    replaces an instruction the model could not obey anyway -- a new concept has to be given
    *some* ID -- and the invented 16-character hashes that followed from it.
    """
    items = value.get("concepts")
    if not isinstance(items, list) or not items:
        raise ValueError("concepts must be a non-empty list")
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("every concept must be an object")
    if any("id" in item for item in items):
        raise ValueError(
            "concepts are referenced by position: give 'ref' for a supplied "
            "concept and integer 'parent' positions, never an 'id'"
        )

    titles, ids, used = [], [], set()
    for item in items:
        title = str(item.get("title") or "").strip()
        if not title:
            raise ValueError("every concept needs a non-empty title")
        ref = item.get("ref")
        if ref is None:
            cid, suffix = stable_id("concept", title), 2
            while cid in used:
                cid = stable_id("concept", f"{title} #{suffix}")
                suffix += 1
        else:
            cid = supplied[_position(ref, len(supplied), "ref")]["id"]
            if cid in used:
                raise ValueError(f"two concepts continue the same supplied concept: ref {ref!r}")
        titles.append(title)
        used.add(cid)
        ids.append(cid)

    parents = [item.get("parent") for item in items]
    roots = [index for index, parent in enumerate(parents) if parent is None]
    if len(roots) != 1:
        raise ValueError("exactly one concept must have a null parent (the root)")

    concepts = [
        {
            "id": ids[index],
            "title": titles[index],
            "takeaway": "",
            "parent_id": None
            if parents[index] is None
            else ids[_position(parents[index], len(items), "parent")],
        }
        for index in range(len(items))
    ]

    links = []
    for item in value.get("claim_links") or []:
        if not isinstance(item, dict):
            raise ValueError("every claim link must be an object")
        if item.get("concept") is None:
            raise ValueError("claim_links[].concept is required")
        target = ids[_position(item["concept"], len(items), "claim_links[].concept")]
        ref = item.get("claim_id")
        if ref not in aliases:
            raise ValueError(
                f"unknown claim reference: {ref}; use claim_1 through claim_{len(aliases)}"
            )
        links.append(
            {"concept_id": target, "claim_id": aliases[ref], "role": item.get("role", "supports")}
        )

    # `pending` is defined as exactly the unlinked claims, so deriving it removes a field the
    # model cannot get right and gains nothing: asked for it, one live response listed 4
    # pending claims when 25 were unlinked.
    assigned = {link["claim_id"] for link in links}
    pending = [cid for cid in aliases.values() if cid not in assigned]

    return {
        "root_concept_id": ids[roots[0]],
        "concepts": concepts,
        "claim_links": links,
        "pending": pending,
    }


def _validate_projection(value, claim_ids):
    count = len(value.get("concepts", []))
    if not 1 <= count <= 18:
        raise ValueError(f"argument projection must contain 1–18 concepts; received {count}")
    candidate = Projection.from_dict(value, claim_ids)
    for concept in candidate.concepts.values():
        depth, parent = 1, concept.parent_id
        while parent is not None:
            depth += 1
            parent = candidate.concepts[parent].parent_id
        if depth > 4:
            raise ValueError("concept tree exceeds 4 levels")
    return candidate


def _node_position(value, count):
    """Read a 0-based node position as an int or a digit string; None when unusable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if 0 <= value < count else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() and 0 <= int(text) < count:
            return str(int(text))
    return None


def _by_position(value, positions, field):
    """Canonicalise a {node position: label} object. Returns (mapping, problem)."""
    if value is None:
        return None, None
    if isinstance(value, list) and len(value) == len(positions):
        value = dict(zip(positions, value))
    if not isinstance(value, dict):
        return None, f"{field} must be an object keyed by node position"
    out = {}
    for key, item in value.items():
        position = _node_position(key, len(positions))
        if position is None:
            return None, (
                f"{field} keys must be node positions 0-{len(positions) - 1}; received {key!r}"
            )
        out[position] = item
    if set(out) != set(positions):
        return None, f"{field} must assign exactly one entry to every listed node"
    return out, None


def _render_top_up(statements, missing, node_count, node_block):
    """Ask for the mapping of just the claims a previous answer left out.

    Self-contained on purpose: it carries the node list, because a follow-up that says "the
    numbers given above" has no "above" to point at. Without the nodes the model cannot comply,
    the top-up loop retries to no effect, and one sample costs five calls instead of two.
    """
    listed = "\n".join(f"{claim}\t{statements[claim]}" for claim in missing)
    return (
        f'判断下列材料各自服务于哪个论证节点，或标记为 "background"。\n\n'
        f"论证节点（用方括号里的编号指代）：\n{node_block}\n\n"
        f"待判断的 {len(missing)} 条材料：\n{listed}\n\n"
        f'每条的取值是上面列出的节点编号（0 到 {node_count - 1}），或 "background"。\n'
        f"只返回这个 JSON，不要附带 labels、roles 或任何其他材料：\n"
        f'{{"mapping":{{"{missing[0]}":"0"}}}}'
    )


def _expand_branches(data, positions):
    """Convert explicit node records; missing/duplicate nodes remain holes for repair."""
    if "branches" not in data:
        return data
    result = {k: v for k, v in data.items() if k != "branches"}
    fields = {"role": "roles", "purpose": "purposes", "next_action": "next_actions"}
    for field in fields.values():
        result[field] = {}
    seen, duplicates = set(), set()
    records = data["branches"] if isinstance(data["branches"], list) else []
    for row in records:
        if not isinstance(row, dict):
            continue
        node = _node_position(row.get("node"), len(positions))
        if node is None:
            continue
        if node in seen:
            duplicates.add(node)
        seen.add(node)
        for key, field in fields.items():
            if key in row:
                result[field][node] = row[key]
    for node in duplicates:
        for field in fields.values():
            result[field].pop(node, None)
    return result


def _render_field_repair(state_context, node_block, statements, mapping, missing_fields):
    import json

    targets = {n for spec in missing_fields.values() for n in spec["nodes"]}
    nodes = [
        line for line in node_block.splitlines() if any(line.startswith(f"[{n}]") for n in targets)
    ]
    material = [f"{cid}: {statements[cid]}" for cid, node in mapping.items() if node in targets]
    definitions = {
        "roles": "重要性：primary=决策关键；supporting=次要支撑；not_needed=不需要。",
        "purposes": "已有材料的用途：conclusion=支撑结论或候选路径；clarify=解释取舍；"
        "both=两者兼有；background=背景或排除解释。research/ask 是动作，不是用途。",
        "next_actions": "下一步行动：research=查证事实；explain=解释已有材料；ask=等待用户选择；hold=暂停。",
    }
    return (
        "局部修正：只判断以下缺失或非法字段，不重新分配材料，不重写已正确字段。\n"
        "假设用户与研究问题（不是用户的实际回答）：\n"
        + state_context
        + "\n目标分支：\n"
        + "\n".join(nodes)
        + "\n映射到这些分支的已有材料：\n"
        + ("\n".join(material) or "没有材料；不要编造已得到的结论。")
        + "\n只补以下节点和字段：\n"
        + json.dumps(missing_fields, ensure_ascii=False)
        + "\n"
        + "\n".join(definitions[f] for f in missing_fields)
        + "\n分支标题即使含调查动作，也不代表已有材料用途。"
        "\n只返回 JSON 对象，以字段名为键，其值以指定节点编号为键、合法标签为值。"
        "不使用无编号数组，不输出 mapping、labels 或其他字段。"
    )


def _normalise_structure(data, claim_ids, positions, research_state=False):
    """Validate one draw and resolve every node reference to a position string.

    Returns ``(draw, problems, partial)``. `draw` is None whenever anything is wrong, `problems`
    says what, and `partial` is the mapping that was salvageable so a targeted top-up can finish
    it rather than re-emitting every claim.
    """
    data = _expand_branches(data, positions)
    count = len(positions)
    problems, normalised = [], {}

    mapping = data.get("mapping")
    if not isinstance(mapping, dict):
        problems.append("mapping must be an object keyed by claim reference")
    else:
        unknown = []
        for claim, value in mapping.items():
            if claim not in claim_ids:
                continue  # a reference we never supplied: not ours to judge
            if isinstance(value, str) and value.strip().lower() == BACKGROUND:
                normalised[claim] = BACKGROUND
                continue
            position = _node_position(value, count)
            if position is None:
                unknown.append(value)
            else:
                normalised[claim] = position
        if unknown:
            problems.append(
                f'mapping must use node positions 0-{count - 1} or "background"; '
                f"received unknown values such as {unknown[:5]}"
            )
    missing = sorted(claim_ids - set(normalised))
    if missing:
        problems.append(f"mapping omits {len(missing)} claim(s), such as {missing[:5]}")

    roles, problem = _by_position(data.get("roles"), positions, "roles")
    if problem:
        problems.append(problem)
    elif roles is None:
        problems.append("roles must assign exactly one entry to every listed node")
    elif any(value not in ("primary", "supporting", "not_needed") for value in roles.values()):
        problems.append("roles must be primary, supporting or not_needed")

    # Labels only ever name a branch for a human to read: a bad one falls back to the
    # deterministic short label instead of failing the whole judgment.
    labels, problem = _by_position(data.get("labels"), positions, "labels")
    if problem is None and labels is not None:
        labels = (
            {key: value.strip() for key, value in labels.items()}
            if all(
                isinstance(value, str) and 1 <= len(value.strip()) <= 12
                for value in labels.values()
            )
            else None
        )

    extra = {}
    if research_state:
        for field, allowed in (("purposes", PURPOSES), ("next_actions", NEXT_ACTIONS)):
            values, problem = _by_position(data.get(field), positions, field)
            if problem or values is None or any(v not in allowed for v in values.values()):
                problems.append(problem or f"{field} must cover every node; values: {allowed}")
            else:
                extra[field] = values
    if problems:
        return None, problems, normalised
    return {"mapping": normalised, "roles": roles, "labels": labels, **extra}, [], normalised


def _majority_field(draws, field, node):
    values = [d[field][node] for d in draws]
    return max(dict.fromkeys(values), key=values.count)


def _parent_title(node, projection):
    """Title of a branch's parent.

    By title, not by position: positions in this prompt number the *branches*, while the
    projection editor's positions number *all* concepts including the root, so a bare index
    here would point at two different things.
    """
    parent = node.get("parent_id")
    for concept in projection.get("concepts", []):
        if concept["id"] == parent:
            return concept["title"]
    return "—"


def _majority_mapping(draws, statements):
    out = {}
    for claim in statements:
        tally = {}
        for draw in draws:
            value = draw["mapping"][claim]
            tally[value] = tally.get(value, 0) + 1
        out[claim] = max(sorted(tally), key=lambda k: tally[k])
    return out


def _majority_labels(draws, positions):
    """Majority label per node; empty when any draw omitted labels."""
    if not all(d.get("labels") for d in draws):
        return {}
    out = {}
    for node in positions:
        tally = {}
        for draw in draws:
            value = draw["labels"][node]
            tally[value] = tally.get(value, 0) + 1
        out[node] = max(sorted(tally), key=lambda k: tally[k])
    return out


def _majority_roles(draws, positions):
    out = {}
    for node in positions:
        tally = {}
        for draw in draws:
            value = draw["roles"][node]
            tally[value] = tally.get(value, 0) + 1
        out[node] = max(sorted(tally), key=lambda k: tally[k])
    return out

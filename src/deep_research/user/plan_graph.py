"""Plan-based E/M evaluation, with free conditional graphs and no claim assignment."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from .llm import LLMUserModel
from ..inference.plan_graph import graph_batch, compare_graphs, update_actual_graph
from ..inference.types import Assessment, Question
from ..inference.question_bundles import select_questions
from ..inference.condition_graphs import propose_conditions, merge_condition_graphs
from copy import deepcopy
import json


class PlanGraphUserModel(LLMUserModel):
    def __init__(
        self,
        model,
        *,
        particle_count=8,
        workers=None,
        max_ask_questions=2,
        evidence_conditions=False,
        user_factors=False,
        incremental_factors=False,
        factor_update_history=False,
        efficient_graphs=False,
        defer_answer_graph=False,
        graph_states=None,
        ask_interval=1,
        exact_sample_gate=False,
        multi_factor_questions=False,
        approximate_gate_threshold=0.0,
        prerequisite_candidates=False,
        fixed_decision_candidates=False,
        factor_contract_init=False,
        factor_semantic_review=False,
        answer_unit_cost=None,
        factor_batch_threshold=None,
        reuse_stable_inputs=False,
        factor_question_style="template",
        **kwargs,
    ):
        self.compact_graphs = kwargs.pop("compact_graphs", False)
        if self.compact_graphs and (not user_factors or factor_batch_threshold is None):
            raise ValueError("compact graphs require the user-factor batch path")
        if user_factors:
            kwargs["max_axes"] = None
        super().__init__(model, particle_count=particle_count, **kwargs)
        self.workers = min(particle_count, 8) if workers is None else workers
        if type(max_ask_questions) is not int or max_ask_questions not in (1, 2):
            raise ValueError("max_ask_questions must be 1 or 2")
        if graph_states is not None and (
            type(graph_states) is not int or graph_states < 1 or not user_factors
        ):
            raise ValueError("graph_states requires user factors and a positive integer")
        if type(ask_interval) is not int or ask_interval < 1:
            raise ValueError("ask_interval must be positive")
        if not 0 <= approximate_gate_threshold < 0.5:
            raise ValueError("approximate gate threshold must be in [0, .5)")
        if fixed_decision_candidates and not user_factors:
            raise ValueError("fixed decision candidates require user factors")
        if answer_unit_cost is not None:
            from ..inference.answer_units import unit_cost

            unit_cost(1, extra_unit_cost=answer_unit_cost)
            if not fixed_decision_candidates:
                raise ValueError("answer-unit costing requires fixed decision candidates")
        self.answer_unit_cost = answer_unit_cost
        if factor_batch_threshold is not None:
            import math

            if (
                not user_factors
                or not math.isfinite(factor_batch_threshold)
                or factor_batch_threshold < 0
            ):
                raise ValueError("factor batch needs user factors and nonnegative finite threshold")
            if evidence_conditions or answer_unit_cost is not None:
                raise ValueError("factor batch cannot use legacy candidate extensions/costing")
        if factor_question_style not in ("template", "elicitation"):
            raise ValueError("unknown factor question style")
        self.factor_question_style = factor_question_style
        self.factor_batch_threshold = factor_batch_threshold
        if reuse_stable_inputs and factor_batch_threshold is None:
            raise ValueError("stable input reuse requires the factor-batch path")
        self.reuse_stable_inputs = reuse_stable_inputs
        self._assessment_corpus = None
        self._last_actual_input_key = None
        self._stable_assessment = None
        self._stable_assessment_key = None
        self.fixed_decision_candidates = fixed_decision_candidates
        self.prerequisite_candidates = (
            prerequisite_candidates
            or fixed_decision_candidates
            or factor_batch_threshold is not None
        )
        self.approximate_gate_threshold = approximate_gate_threshold
        self.ask_interval = ask_interval
        self._last_ask_assessment_round = None
        self._ask_assessment_count = 0
        self.max_ask_assessments = None
        self.shown_findings = []
        self.exact_sample_gate = exact_sample_gate
        self.multi_factor_questions = multi_factor_questions
        self.graph_states = graph_states
        self.efficient_graphs = efficient_graphs
        self.defer_answer_graph = defer_answer_graph
        if efficient_graphs and not user_factors:
            raise ValueError("efficient graphs requires user factors")
        self._previous_bundle = None
        self._bundle_plan = None
        self._last_actual = None
        self.max_ask_questions = max_ask_questions
        self.plan = {}
        self.previous_graph = None
        self.previous_plan = None
        self.public_context = ""
        self.evidence_conditions = evidence_conditions
        self.user_factors = user_factors
        self.incremental_factors = incremental_factors
        if factor_update_history and not incremental_factors:
            raise ValueError("factor update history requires incremental factors")
        from .factor_history import FactorUpdateHistory

        self._factor_history = FactorUpdateHistory() if factor_update_history else None
        if incremental_factors and not user_factors:
            raise ValueError("incremental factors requires user_factors")
        self.factor_status = {}
        self.factor_coverage = []
        self.factor_contract_init = factor_contract_init
        self.factor_semantic_review = factor_semantic_review
        self.factor_contracts = None
        self.factor_initialization_audit = None
        self._graph_cache = {}
        self._score_cache = {}
        if user_factors and evidence_conditions:
            raise ValueError("Do not combine experimental user factors and condition extension")

    def initialize(self, query, context):
        self._assessment_corpus = None
        self._last_actual_input_key = None
        self._stable_assessment = None
        self._stable_assessment_key = None
        if not self.user_factors:
            return super().initialize(query, context)
        from ..belief.particle import ParticleBelief
        from ..prompts.user_factors import INITIAL

        if self._factor_history is not None:
            from .factor_history import FactorUpdateHistory

            self._factor_history = FactorUpdateHistory()
        self.query, self.public_context = query, context
        if self.factor_contract_init:
            from ..inference.factor_contracts import initialize_with_contracts

            result = initialize_with_contracts(
                self.model,
                query,
                context,
                self.particle_count,
                semantic_review=self.factor_semantic_review,
            )
            self.factor_status = result["factor_status"]
            self.factor_coverage = result["coverage"]
            self.factor_contracts = result["contracts"]
            self.factor_initialization_audit = {
                k: result[k]
                for k in (
                    "initial_contracts",
                    "review",
                    "kind_repair",
                    "rho_reasons",
                    "state_repair_error",
                )
            }
            self._validate_factors(result["parameters"])
            return ParticleBelief.from_dict(result["parameters"])
        payload = {"query": query, "context": context}
        for attempt in range(2):
            try:
                data = self._call("initialize_factors", INITIAL, payload)
                self._validate_factors(data)
                return ParticleBelief.from_dict(data)
            except (ValueError, TypeError, KeyError) as exc:
                if attempt:
                    raise
                payload = {**payload, "repair_error": str(exc)}

    def _validate_factors(self, data):
        if set(data) != {"axes", "particles"}:
            raise ValueError("factor schema/axis budget")
        if not 1 <= len(data["particles"]) <= self.particle_count:
            raise ValueError("factor support budget")
        if any(
            not isinstance(v, str) or not v.strip()
            for p in data["particles"]
            for v in p["preferences"].values()
        ):
            raise ValueError("finite factor values must be explicit named alternatives")
        if any(
            not a["description"].startswith(
                ("[preference]", "[resource]", "[constraint]", "[context]")
            )
            for a in data["axes"]
        ):
            raise ValueError("factor description must declare kind")

    def _call(self, name, instruction, data):
        if self.user_factors and name == "reestimate":
            from ..prompts.user_factors import REESTIMATE

            instruction = REESTIMATE
            if self.incremental_factors:
                from ..prompts.user_factors import REESTIMATE_DELTA

                instruction = REESTIMATE_DELTA
            data = {
                **data,
                "factor_status": self.factor_status,
                "factor_coverage": self.factor_coverage,
            }
        history_call = self._factor_history is not None and name == "reestimate"
        if history_call:
            from ..utils.trace import action_scope
            from ..utils.json import extract_json

            prompt, prepared = self._factor_history.prepare(instruction, data)
            with action_scope(getattr(self.model, "observer", None), "user." + name):
                value = extract_json(self.model.run(prompt))
            if self.incremental_factors:
                from ..inference.factor_delta import normalize_factor_delta

                normalized = normalize_factor_delta(value)
                observer = getattr(self.model, "observer", None)
                if observer and normalized != value:
                    observer.emit(
                        "user.factor_patch.canonicalized",
                        "Removed exact per-state copies of shared values",
                    )
                value = normalized
            raw_patch = deepcopy(value)
        else:
            value = super()._call(name, instruction, data)
        if self.user_factors and self.incremental_factors and name == "reestimate":
            from ..inference.factor_delta import apply_factor_delta

            parameters, status = apply_factor_delta(data["belief"], self.factor_status, value)
            value = {
                "parameters": parameters,
                "factor_status": status,
                "explanation": value["explanation"],
            }
        if self.user_factors and name in ("initialize_factors", "reestimate"):
            from ..inference.factor_status import (
                validate_status,
                validate_reopened_support,
                validate_unresolved_support,
            )
            from ..belief.particle import ParticleBelief

            status = value.pop("factor_status")
            coverage = (
                value.pop("coverage") if name == "initialize_factors" else self.factor_coverage
            )
            parameters = value["parameters"] if name == "reestimate" else value
            self._validate_factors(parameters)
            ParticleBelief.from_dict(parameters)
            validate_status(status, parameters["axes"], data)
            validate_reopened_support(status, self.factor_status, parameters)
            validate_unresolved_support(status, parameters)
            if not isinstance(coverage, list) or not coverage:
                raise ValueError("initialization needs task dependency coverage")
            if name == "initialize_factors":
                ids = {a["id"] for a in parameters["axes"]}
                for row in coverage:
                    if any(
                        not isinstance(row.get(k), str) or not row[k].strip()
                        for k in ("deliverable", "dependency", "reason")
                    ):
                        raise ValueError("coverage needs deliverable, dependency and reason")
                    if (
                        not isinstance(row.get("factor_ids"), list)
                        or not set(row["factor_ids"]) <= ids
                    ):
                        raise ValueError("coverage refers to unknown factors")
            self.factor_status, self.factor_coverage = status, coverage
            if history_call:
                self._factor_history.commit(prompt, prepared, raw_patch, parameters, status)
        return value

    def reestimate(self, belief, request):
        self.query, self.public_context = request.query, request.context
        self._assessment_corpus = deepcopy(request.corpus)
        shown = set(request.shown_claim_ids)
        self.shown_findings = [
            {"id": c["id"], "statement": c["statement"]}
            for c in request.corpus.get("claims", [])
            if c["id"] in shown
        ]
        return super().reestimate(belief, request)

    def _score(self, belief):
        # Input claims intentionally unused at this boundary. E parameter estimation and
        # final report retain the evidence corpus; persona/graph generation uses plan only.
        if not belief.axes:
            return (
                [],
                {},
                {
                    "selected_issue": None,
                    "prior_dispersion": None,
                    "action": "research",
                    "question_scores": [],
                    "reason": "No active preference axes; world stability still requires assessment",
                },
            )
        samples = (
            belief.expectation_samples()
            if self.user_factors
            else belief.balanced_samples(self.particle_count, self.sample_seed)
        )
        if self.approximate_gate_threshold:
            from ..inference.sample_gate import concentrated_support, approximate_skip

            # Inspect full support BEFORE representative-state reduction.
            audit = concentrated_support(
                [s.preferences for s in samples],
                [s.weight for s in samples],
                self.approximate_gate_threshold,
            )
            if audit:
                return samples, {}, approximate_skip("concentrated sampled states", audit)
        reduction = None
        if self.graph_states is not None:
            from ..inference.state_reduction import reduce_states

            samples, reduction = reduce_states(samples, self.graph_states)
        if self.exact_sample_gate:
            from ..inference.sample_gate import deduplicate_samples, no_question_score

            samples, duplicates = deduplicate_samples(samples)
            if len(samples) <= 1:
                return samples, {}, no_question_score("identical sampled states", duplicates)
        history = [
            {"question": o["question"], "answer": o["text"]}
            for o in belief.observations
            if o.get("kind") == "answer"
        ]
        cache_key = json.dumps(
            [
                self.query,
                self.public_context,
                self.plan,
                belief.estimation_parameters(),
                history,
                self.factor_status,
                self.graph_states,
                self.shown_findings,
                self.compact_graphs,
                self.factor_question_style,
                self.factor_contracts,
                self.factor_batch_threshold,
            ],
            sort_keys=True,
        )
        if self.user_factors and cache_key in self._score_cache:
            samples, bundle, score = deepcopy(self._score_cache[cache_key])
            score["score_cache_hit"] = True
            return samples, bundle, score
        graph_plan = (
            {**self.plan, "shown_findings": self.shown_findings}
            if self.shown_findings
            else self.plan
        )
        if self.compact_graphs:
            from ..inference.compact_graphs import compact_graph_batch

            bundle = compact_graph_batch(
                self.model,
                self.query,
                graph_plan,
                belief,
                samples,
                context=self.public_context,
                history=history,
                factor_status=self.factor_status,
                workers=self.workers,
                cache=self._graph_cache,
            )
        elif self.prerequisite_candidates:
            from ..inference.prerequisite_graphs import prerequisite_graph_batch

            bundle = prerequisite_graph_batch(
                self.model,
                self.query,
                graph_plan,
                belief,
                samples,
                context=self.public_context,
                history=history,
                workers=self.workers,
            )
        else:
            bundle = graph_batch(
                self.model,
                self.query,
                self.plan,
                belief,
                samples,
                context=self.public_context,
                history=history,
                workers=self.workers,
                user_factors=self.user_factors,
                cache=self._graph_cache if self.user_factors else None,
                efficient=self.efficient_graphs,
                previous_bundle=self._previous_bundle,
                previous_plan=self._bundle_plan,
            )
        if self.efficient_graphs:
            self._previous_bundle = deepcopy(bundle)
            self._bundle_plan = deepcopy(self.plan)
        if (
            self.exact_sample_gate
            and len({json.dumps(g, sort_keys=True) for g in bundle["graphs"].values()}) == 1
        ):
            return samples, bundle, no_question_score("identical generated graphs", duplicates)
        if self.approximate_gate_threshold and not (reduction or {}).get("lost_values"):
            from ..inference.sample_gate import concentrated_support, approximate_skip

            audit = concentrated_support(
                [bundle["graphs"][s.id] for s in samples],
                [s.weight for s in samples],
                self.approximate_gate_threshold,
            )
            if audit:
                return samples, bundle, approximate_skip("concentrated generated graphs", audit)
        comparator = compare_graphs
        if self.prerequisite_candidates:
            from ..inference.prerequisite_graphs import compare_combined_prerequisites

            comparator = compare_combined_prerequisites
        if self.fixed_decision_candidates:
            from ..inference.fixed_decisions import compare_fixed_decisions

            comparator = compare_fixed_decisions
        if self.factor_batch_threshold is not None:
            from ..inference.factor_batch import compare_factor_batch

            score = compare_factor_batch(
                self.model,
                bundle,
                belief,
                samples,
                query=self.query,
                history=history,
                factor_status=self.factor_status,
                conditions=(self.factor_contracts or {}).get("conditions", []),
                threshold=self.factor_batch_threshold,
                shown_findings=self.shown_findings,
                allow_geometry_repair=self.compact_graphs,
                question_style=self.factor_question_style,
            )
        else:
            score = comparator(
                self.model,
                bundle,
                belief,
                samples,
                query=self.query,
                history=history,
                live_context={"plan": self.plan},
                user_factors=self.user_factors,
                factor_status=self.factor_status if self.user_factors else None,
                compact=self.efficient_graphs,
                multi_factor_questions=self.multi_factor_questions,
                **(
                    {
                        "answer_unit_cost": self.answer_unit_cost,
                        "shown_findings": self.shown_findings,
                    }
                    if self.fixed_decision_candidates
                    else {}
                ),
            )
        if reduction is not None:
            score["state_reduction"] = reduction
        if self.user_factors:
            score.update(factor_status=deepcopy(self.factor_status), score_cache_hit=False)
            self._score_cache[cache_key] = deepcopy((samples, bundle, score))
        return samples, bundle, score

    def _stable_input_key(self, belief):
        """Material input identity, not a learned similarity or convergence tolerance.

        For a completed plan, goals/status remain operative; current_focus is a
        progress summary. Any external gap must reopen/add an explicit goal. Keep
        focus verbatim for all unfinished plans. Never ignore evidence or answers.
        """
        if not self.reuse_stable_inputs or self._assessment_corpus is None:
            return None
        if any(
            o.get("pending_estimation") for o in belief.observations if o.get("kind") == "answer"
        ):
            return None
        import hashlib

        plan = deepcopy(self.plan)
        goals = plan.get("goals", [])
        if plan.get("status") == "done" and goals and all(g.get("status") == "done" for g in goals):
            plan.pop("current_focus", None)
        answers = [
            {k: o[k] for k in ("question", "text", "source") if k in o}
            for o in belief.observations
            if o.get("kind") == "answer"
        ]
        shown = sorted(
            {
                cid
                for o in belief.observations
                if o.get("kind") == "exposure"
                for cid in o.get("claim_ids", [])
            }
        )
        value = [
            self.query,
            self.public_context,
            plan,
            self._assessment_corpus,
            belief.estimation_parameters(),
            getattr(belief, "constraints", []),
            answers,
            shown,
            self.factor_status,
            self.factor_contracts,
            self.factor_batch_threshold,
            self.graph_states,
            self.sample_seed,
            self.compact_graphs,
            self.factor_question_style,
        ]
        return hashlib.sha256(
            json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    def _remember_stable_assessment(self, belief, result, round_no):
        state = result.research_state
        key = self._stable_input_key(belief)
        goals = self.plan.get("goals", [])
        complete = (
            self.plan.get("status") == "done"
            and goals
            and all(g.get("status") == "done" for g in goals)
        )
        if (
            key is not None
            and result.action == "research"
            and result.question is None
            and complete
            and state.get("ask_evaluated")
            and state.get("dispersion_measured")
            and not state.get("ask_assessment_error")
            and not state.get("actual_graph_stale")
        ):
            self._stable_assessment_key = key
            self._stable_assessment = deepcopy(result)
            self._stable_assessment.research_state["assessment_source_round"] = round_no

    def _reuse_stable_assessment(self, belief, research_value):
        key = self._stable_input_key(belief)
        cached = self._stable_assessment
        if key is None or cached is None or key != self._stable_assessment_key:
            return None
        if self.previous_graph != cached.research_state.get("shared_graph"):
            return None
        result = deepcopy(cached)
        result.research_value = research_value
        result.research_state.update(
            assessment_reused=True,
            reuse_certified=True,
            assessment_input_fingerprint=key,
            score_cache_hit=True,
            ask_evaluated=True,
            reason="Same task, evidence, shown material, answers, posterior, factor status and operative plan",
            world_change={
                "changed": False,
                "reason": "Same material inputs and same previously published graph; reused without generation",
            },
        )
        self._last_actual = {
            k: deepcopy(result.research_state[k]) for k in ("shared_graph", "world_change")
        }
        return result

    def completion_certificate(self, belief, assessment, round_no):
        """One closing check immediately after a successful complete/no-Ask node.

        This is an explicit alternative stop policy, not two independent quiet
        measurements. Reuse alone is insufficient without its actual cached source.
        """
        if assessment is None or assessment.action != "research" or assessment.question is not None:
            return None
        state = assessment.research_state
        source = state.get("assessment_source_round")
        key = self._stable_input_key(belief)
        if (
            type(source) is not int
            or source != round_no - 1
            or key is None
            or self._stable_assessment is None
            or key != self._stable_assessment_key
            or self._stable_assessment.research_state.get("assessment_source_round") != source
            or not state.get("assessment_reused")
            or not state.get("reuse_certified")
            or state.get("assessment_input_fingerprint") != key
            or not state.get("ask_evaluated")
            or not state.get("dispersion_measured")
            or state.get("actual_graph_stale")
            or state.get("ask_assessment_error")
            or state.get("world_change", {}).get("changed") is not False
            or self.previous_graph != state.get("shared_graph")
        ):
            return None
        return dict(
            rule="complete evidence plus one unchanged-input closing check",
            ready_round=source,
            closing_round=round_no,
            input_fingerprint=key,
            source_action="research",
            valuable_ask=False,
        )

    def _actual(self, belief):
        key = self._stable_input_key(belief)
        if (
            key is not None
            and key == self._last_actual_input_key
            and self._last_actual is not None
            and self.previous_graph == self._last_actual["shared_graph"]
        ):
            result = deepcopy(self._last_actual)
            result.update(
                actual_input_reused=True,
                actual_input_fingerprint=key,
                world_change={
                    "changed": False,
                    "reason": "Identical material inputs; retained actual graph",
                },
            )
            return result
        result = update_actual_graph(
            self.model,
            self.query,
            self.plan,
            belief,
            context=self.public_context,
            previous_graph=self.previous_graph,
            previous_plan=self.previous_plan,
            incremental=self.efficient_graphs,
        )
        self._last_actual = deepcopy(result)
        self._last_actual_input_key = key
        return result

    def evaluate(self, belief, claims, research_value, projection=None):
        from ..utils.trace import trace_context

        round_no = trace_context.get().get("round", 1)
        reused = self._reuse_stable_assessment(belief, research_value)
        if reused is not None:
            return reused
        if (
            self.max_ask_assessments is not None
            and self._ask_assessment_count >= self.max_ask_assessments
        ):
            result = self._unassessed(self._actual(belief), research_value)
            result.research_state.update(reason="Ask opportunity budget used", scheduled_skip=True)
            return result
        if (
            self._last_ask_assessment_round is not None
            and round_no - self._last_ask_assessment_round < self.ask_interval
        ):
            result = self._unassessed(self._actual(belief), research_value)
            result.research_state.update(
                reason="Scheduled Ask assessment skipped",
                scheduled_skip=True,
                ask_interval=self.ask_interval,
                last_assessment_round=self._last_ask_assessment_round,
            )
            return result
        # Evaluate the first research result immediately; later opportunities are
        # relative to the last assessment, including a gate that skips its models.
        self._last_ask_assessment_round = round_no
        self._ask_assessment_count += 1
        with ThreadPoolExecutor(max_workers=2) as pool:
            actual = pool.submit(copy_context().run, self._actual, belief)
            scoring = pool.submit(copy_context().run, self._score, belief)
            view = actual.result()
            try:
                samples, bundle, score = scoring.result()
            except Exception as exc:
                return self._unassessed(view, research_value, error=str(exc))
        if self.evidence_conditions:
            history = [
                {"question": o["question"], "answer": o["text"]}
                for o in belief.observations
                if o.get("kind") == "answer"
            ]
            try:
                conditions = propose_conditions(
                    self.model,
                    self.query,
                    self.public_context,
                    view["shared_graph"],
                    claims,
                    history,
                )
                if conditions:
                    if not score.get("views"):
                        score = dict(
                            score,
                            catalog=[],
                            views={
                                "shared": {
                                    "concepts": view["shared_graph"]["concepts"],
                                    "treatments": [],
                                }
                            },
                        )
                        weights = {"shared": 1.0}
                    else:
                        weights = {s.id: s.weight for s in samples}
                    score = merge_condition_graphs(
                        score, conditions, view["shared_graph"], claims, weights, clarity=0.4
                    )
                score["condition_candidates"] = conditions
            except Exception as exc:
                # Preserve preference policy, but do not report joint convergence
                # after an unmeasured condition assessment.
                return self._unassessed(
                    view, research_value, error="Condition assessment: " + str(exc)
                )
        question = None
        batch_mode = self.factor_batch_threshold is not None and "selected_axis_ids" in score
        selection = (
            None
            if batch_mode
            else select_questions(
                score,
                score.get("catalog", []),
                score.get("views", {}),
                max_questions=self.max_ask_questions,
            )
        )
        value = selection["net_gain"] if selection else 0.0
        if batch_mode and score["action"] == "ask":
            value = score["batch_gate_margin"]
            question = Question(
                score["selected_axis_ids"][0],
                score["question"],
                score["answers"],
                cost=self.factor_batch_threshold,
                axis_ids=score["selected_axis_ids"],
            )
            score["ask_value_semantics"] = (
                "maximum per-factor threshold margin, not joint batch VOI"
            )
        if "schedule" in score:
            research_value = score["schedule"]["research"]
            value = score["schedule"]["ask"]
            score["ask_value_semantics"] = (
                "candidate joint weighted risk reduction before action choice"
            )
        if selection:
            score["single_question_action"] = score["action"]
            score["selection"] = selection
            score["action"] = selection["action"]
            question = Question(
                selection["axis_ids"][0],
                selection["question"],
                selection["answers"],
                cost=selection["cost"],
                axis_ids=selection["axis_ids"],
            )
        result = Assessment(
            score["prior_dispersion"] if score["prior_dispersion"] is not None else 1.0,
            question,
            value,
            research_value,
            score["action"],
            {},
            samples,
            {},
            score["question_scores"],
        )
        result.research_state = {
            **score,
            "version": "plan-graph.v2",
            "net_gain_threshold": 0.0,
            "bundle": bundle,
            "dispersion_measured": score["prior_dispersion"] is not None,
            "ask_evaluated": not bool(score.get("approximate_gate")),
            **view,
        }
        self._remember_stable_assessment(belief, result, round_no)
        return result

    def _unassessed(self, view, research_value, error=None):
        result = Assessment(1.0, None, 0.0, research_value, "research", {})
        result.research_state = {
            "version": "plan-graph.v2",
            **view,
            "ask_evaluated": False,
            "dispersion_measured": False,
            "ask_assessment_error": error,
            "reason": "Ask evaluation failed"
            if error
            else "Ask assessment deferred until next research round",
        }
        return result

    def evaluate_after_answer(self, belief, claims, research_value, projection=None):
        # Do not regenerate personas/particle graphs. A fresh Ask assessment is required
        # next round before declaring joint stability.
        if self.defer_answer_graph and self._last_actual is not None:
            result = self._unassessed(deepcopy(self._last_actual), research_value)
            result.research_state.update(
                actual_graph_stale=True,
                reason="Answer is active; graph update deferred to next research round",
            )
            return result
        return self._unassessed(self._actual(belief), research_value)

    def evaluate_final(self, belief, claims, research_value, projection=None):
        return self._unassessed(self._actual(belief), research_value)

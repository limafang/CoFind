"""Exclusive Stop/Ask/Research scheduling under one shared action budget."""

from dataclasses import asdict, replace
from copy import deepcopy
from deep_research.workflow import ResearchWorkflow, RunResult
from deep_research.user.estimation import EstimationRequest
from deep_research.researcher.base import ResearchBatch
from deep_research.outputs import finish_run
from deep_research.utils.trace import action_scope
from .inference.factor_status import conditional_assumptions, can_research
from .plan_workflow import PlanGraphWorkflow
from .config import WorkflowConfig
from .inference.lazy_plan_sync import review


def select_action(stop_ready, assessment, used, limit):
    if stop_ready:
        return "stop"
    if used >= limit:
        return "budget"
    return "ask" if assessment.action == "ask" and assessment.question is not None else "research"


def pending_research_factors(state, threshold, covered=()):
    names = {c["id"]: c["display_name"] for c in state.get("current_conditions", [])}
    ranked = []
    for row in state.get("question_scores", []):
        fid = row["axis_id"]
        status = row.get("status") or state.get("factor_status", {}).get(fid, {}).get(
            "state", "askable"
        )
        if fid in covered or not can_research(status):
            continue
        if "research_selected" in row:
            # Importance has already been evaluated. Weight ranks R priorities;
            # thresholding it again would reintroduce the rho-dependent gap.
            if not row["research_selected"] or row["clear_gain"] <= threshold:
                continue
            value = row["research_score"]
        else:
            value = row.get("research_score")
            if value is None:
                value = (1 - row["rho"]) * row["clear_gain"]
            if value <= threshold:
                continue
        ranked.append(dict(factor_id=fid, factor=names.get(fid, fid), priority=round(value, 6)))
    ranked.sort(key=lambda x: -x["priority"])
    return ranked


def evidence_hint(state, threshold, covered=()):
    if not state.get("ask_evaluated") or state.get("actual_graph_stale"):
        return None
    ranked = pending_research_factors(state, threshold, covered)
    if not ranked:
        return None
    return dict(
        instruction="For the highest useful external check, fill missing evidence or reuse sufficient findings. Private records and preferences must come from the user.",
        factors=ranked,
    )


class ThreeActionWorkflow(PlanGraphWorkflow):
    """Default shared-budget Ask / Research / Stop workflow, without installers."""

    def __init__(self, *args, evidence_threshold=0.12, **kwargs):
        kwargs.setdefault("config", WorkflowConfig(max_rounds=12))
        super().__init__(*args, **kwargs)
        if self.user is None:
            raise ValueError("ThreeActionWorkflow requires a user role")
        self.evidence_threshold = evidence_threshold

    def _guard(self, c):
        if c.errors or c.issues:
            raise RuntimeError("Workflow failed: " + str(c.errors or c.issues))
        if self.user.last and self.user.last.research_state.get("ask_assessment_error"):
            raise RuntimeError(self.user.last.research_state["ask_assessment_error"])

    def _decision(self, c, batch):
        self.user.actions.plan = c.plan.to_dict()
        corpus = c.graph.compact_corpus()
        assessment = None
        with action_scope(self.observer, "user.step", round=c.graph.rounds):
            with self.user.turn(
                corpus["claims"], self.recorder, c.graph.rounds, c.projection.to_dict()
            ) as turn:
                if batch is not None:
                    self.user.expose(turn)
                request = EstimationRequest(
                    query=c.query,
                    context=self.user.explicit_context,
                    corpus=corpus,
                    projection=c.projection.to_dict(),
                    stage="research" if batch is not None else "answer",
                    research=[asdict(b) for b in batch.response.claim_blocks]
                    if batch is not None and batch.response is not None
                    else [],
                    shown_claim_ids=turn.audit.get("shown_claim_ids", []),
                )
                if batch is not None or self.user.pending_answers:
                    self.user.reestimate(turn, request)
                else:
                    turn.estimation_request = request
                assessment = self.user.evaluate(turn)
            if assessment is None:
                raise RuntimeError(
                    "User decision failed: " + str(turn.audit.get("error", "missing assessment"))
                )
            self._guard(c)
        c.user_context = self.user.context()
        self._update_projection(c)
        return assessment

    def _stop_ready(self, c, pending_plan_answers=(), researches=None):
        if pending_plan_answers:
            return False
        if researches is not None and researches < 1:
            return False
        # Same completed-plan + identical-input closing certificate as control,
        # checked without consuming an information-acquisition action.
        a = self.user.last
        goals = c.plan.goals
        if (
            not a
            or a.research_state.get("empty_question_skipped")
            or a.action == "ask"
            or self.user.pending_answers
            or c.errors
            or c.issues
            or c.plan.status != "done"
            or not goals
            or not all(g.status == "done" for g in goals)
        ):
            return False
        covered = getattr(self, "_researched_r_factors", ())
        if pending_research_factors(a.research_state, self.evidence_threshold, covered):
            return False
        reused = self.user.actions._reuse_stable_assessment(
            self.user.belief, self.user.research_value
        )
        if reused is None:
            return False
        certificate = self.user.actions.completion_certificate(
            self.user.belief, reused, c.graph.rounds + 1
        )
        if certificate is None:
            return False
        self.recorder.json(
            "completion-check.json",
            dict(
                certificate,
                scheduler="exclusive-three-action",
                closing_check_consumes_action=False,
                researched_r_factors=sorted(covered),
            ),
        )
        return True

    def _refresh_research_coverage(self, state):
        cooldown = getattr(self.user.actions, "_ask_cooldown", ())
        current = {
            row["axis_id"]: (row.get("status") == "need_research", row["axis_id"] in cooldown)
            for row in state.get("question_scores", [])
        }
        for fid, (needs_research, cooled) in current.items():
            previously_needed, previously_cooled = self._r_factor_states.get(fid, (False, False))
            if (needs_research and not previously_needed) or (cooled and not previously_cooled):
                self._researched_r_factors.discard(fid)
        self._researched_r_factors.intersection_update(current)
        self._r_factor_states = current

    def _clear_stable_assessment(self):
        self.user.actions._stable_assessment = None
        self.user.actions._stable_assessment_key = None

    def _sync_plan_answers(self, c, pending, researches=0):
        # Mutation and queue acknowledgement occur only after successful parsing.
        payload = dict(
            query=c.query,
            user_context=self.user.explicit_context,
            plan=c.plan.to_dict(),
            new_answers=deepcopy(pending),
            researches_completed=researches,
            actual_answer_history=[
                deepcopy(o) for o in self.user.belief.observations if o.get("kind") == "answer"
            ],
            existing_findings=c.graph.compact_corpus()["claims"],
        )
        with action_scope(self.observer, "plan.sync", round=c.graph.rounds):
            plan, verdict, raw = review(self.user.actions.model, payload)
        self.recorder.json(
            f"plan-sync-{c.graph.rounds}.json",
            dict(input=payload, verdict=verdict, raw=raw, searches=0, action_cost=0),
        )
        c.plan = plan
        c.feedback["plan_sync"] = dict(actual_answers=deepcopy(pending), **verdict)
        self.user.actions.plan = c.plan.to_dict()
        pending.clear()
        self.user.actions.pending_plan_sync = False
        self._clear_stable_assessment()
        if (
            verdict["sufficient"]
            and self.user.last
            and not self.user.last.research_state.get("empty_question_skipped")
        ):
            self.user.actions._remember_stable_assessment(
                self.user.belief, self.user.last, c.graph.rounds
            )

    def _leave_ask_phase(self, c, assessment, pending, used, researches=0):
        # Only review plan sufficiency when an already-done plan receives new answers
        # and budget remains. Unfinished plans are reconciled directly by Pi on the next
        # research turn, and exhausted budgets proceed directly to report writing.
        if (
            pending
            and assessment.action != "ask"
            and used < self.config.max_rounds
            and c.plan.status == "done"
        ):
            self._sync_plan_answers(c, pending, researches=researches)

    def _research_feedback(self, c, answers):
        state = self.user.last.research_state
        revision = {}
        if c.feedback.get("plan_sync"):
            revision["plan_sync"] = deepcopy(c.feedback["plan_sync"])
        if answers:
            revision.update(previous_plan_status=c.plan.status, actual_answers=deepcopy(answers))
            c.plan.status = "researching"
        hint = evidence_hint(state, self.evidence_threshold, self._researched_r_factors)
        if hint:
            revision["evidence_priority"] = hint
            self.observer.emit(
                "research.evidence_priority",
                "Passed ranked factors to the researcher",
                round=c.graph.rounds,
                source_round=c.graph.rounds - 1,
                factors=hint["factors"],
            )
        revision["conditional_assumptions"] = dict(
            instruction="Private conditions unavailable before the report: cover conditional branches or verification checklists, not attempts to unlock them by public search.",
            factors=conditional_assumptions(self.user.belief.factors),
        )
        c.feedback["plan_revision"] = revision

    def run(self, query):
        with action_scope(self.observer, "research.run"):
            self._researched_r_factors = set()
            self._r_factor_states = {}
            # Skip the control's pre-loop Ask: first Ask must count toward 12.
            c = ResearchWorkflow._initialize(self, query)
            self._guard(c)
            self.user.actions.ask_interval = 1
            self.user.actions.max_ask_assessments = None
            for name, attr in [
                ("initial-factor-contracts.json", "factor_contracts"),
                ("initial-factor-audit.json", "factor_initialization_audit"),
            ]:
                value = getattr(self.user.actions, attr, None)
                if value is not None:
                    self.recorder.json(name, value)
            used = asks = researches = decision_rounds = 0
            batch = None
            pending_plan_answers = []
            history = []
            assessment = None
            termination = "shared action budget exhausted"
            while True:
                if used >= self.config.max_rounds:
                    self.observer.emit(
                        "scheduler.decision",
                        "Exclusive action selected",
                        used=used,
                        action="budget",
                    )
                    break
                c.graph.rounds = used
                self.user.actions.pending_plan_sync = (
                    bool(pending_plan_answers) and c.plan.status == "done"
                )
                if pending_plan_answers:
                    self._clear_stable_assessment()
                streak = 0
                for previous in reversed(history):
                    if previous["action"] != "ask":
                        break
                    streak += 1
                self.user.actions._consecutive_asks = streak
                self.user.actions._research_covered = set(self._researched_r_factors)
                assessment = self._decision(c, batch)
                batch = None
                decision_rounds += 1
                skipped = False
                if (
                    used < self.config.max_rounds
                    and assessment.action == "ask"
                    and assessment.question is not None
                ):
                    if not self.user.prepare_question():
                        skipped = True
                        self.observer.emit(
                            "user.question.skipped",
                            "No answerable question; no Ask budget spent",
                            round=used,
                        )
                        self._clear_stable_assessment()
                self._refresh_research_coverage(assessment.research_state)
                self._leave_ask_phase(
                    c, assessment, pending_plan_answers, used, researches=researches
                )
                ready = (
                    False
                    if skipped
                    else self._stop_ready(c, pending_plan_answers, researches=researches)
                )
                selected = select_action(ready, assessment, used, self.config.max_rounds)
                self.observer.emit(
                    "scheduler.decision", "Exclusive action selected", used=used, action=selected
                )
                if selected in ("stop", "budget"):
                    if selected == "stop":
                        termination = (
                            "complete evidence and no valuable Ask; unchanged-input closing check"
                        )
                    break
                used += 1
                c.graph.rounds = used
                if selected == "ask":
                    asks += 1
                    asked_ids = list(assessment.question.axis_ids)
                    with action_scope(self.observer, "user.ask", round=used):
                        with self.user.turn(
                            c.graph.compact_corpus()["claims"],
                            self.recorder,
                            used,
                            c.projection.to_dict(),
                        ) as turn:
                            turn.estimation_request = EstimationRequest(
                                query=query,
                                context=self.user.explicit_context,
                                corpus=c.graph.compact_corpus(),
                                projection=c.projection.to_dict(),
                                stage="answer",
                            )
                            answer = self.user.request_answer(turn)
                            if answer is not None:
                                self._researched_r_factors.difference_update(asked_ids)
                                pending_plan_answers.append(
                                    dict(question=turn.audit["question"], text=answer)
                                )
                                self.user.update_answer(turn, answer)
                        self._guard(c)
                    added = {"added_claims": 0, "added_evidence": 0, "ask_only": True}
                    record_batch = ResearchBatch(None, "Ask-only action; no research request.")
                else:
                    researches += 1
                    self._research_feedback(c, pending_plan_answers)
                    targeted = (
                        c.feedback.get("plan_revision", {})
                        .get("evidence_priority", {})
                        .get("factors", [])
                    )
                    request = c.research_request(self.config.max_rounds, self.user.context())
                    if self.user.last and self.user.last.research_state.get("actual_graph_skipped"):
                        request = replace(request, graph_summary={})
                    batch = self.researcher.research(request)
                    added = self._ingest(c, batch)
                    if batch.response is not None and not batch.errors:
                        self._researched_r_factors.update(row["factor_id"] for row in targeted)
                    self.recorder.research_checkpoint(
                        c.graph, c.plan, batch.raw_response, c.feedback
                    )
                    record_batch = batch
                    pending_plan_answers = []
                history.append(
                    dict(step=used, action=selected, ask_actions=asks, research_actions=researches)
                )
                assert asks + researches == used <= self.config.max_rounds
                self.recorder.json(
                    "action-budget.json",
                    dict(
                        limit=self.config.max_rounds,
                        used=used,
                        asks=asks,
                        researches=researches,
                        history=history,
                        researched_r_factors=sorted(self._researched_r_factors),
                    ),
                )
                self._record_round(c, record_batch, added)
            c.graph.rounds = used
            c.user_context = self.user.context()
            c.feedback["researched_unresolved_factors"] = (
                sorted(
                    self._researched_r_factors.intersection(
                        row["factor_id"]
                        for row in pending_research_factors(
                            assessment.research_state, self.evidence_threshold
                        )
                    )
                )
                if assessment is not None
                else []
            )
            finish_run(c, termination, self.projector, self.writer, self.recorder, self.observer)
            result = RunResult(
                query, c.plan, c.graph, c.feedback, termination, used, c.errors, c.issues
            )
            self.recorder.json(
                "run-summary.json",
                dict(
                    rounds=used,
                    decision_rounds=decision_rounds,
                    research_requests=researches,
                    ask_actions=asks,
                    action_budget=self.config.max_rounds,
                    history=history,
                    termination=termination,
                    status=result.status,
                    errors=result.errors,
                    issues=result.issues,
                ),
            )
            return result

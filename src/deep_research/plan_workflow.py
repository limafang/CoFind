"""Experimental full pipeline adapter for free plan/persona graphs.

Reuses research, evidence, full posterior updates, interaction, user-side stability and
report writing. An independent M-side call updates the actual view and judges world
movement; the original strict posterior gate remains separate. Neither gate alone stops.
"""

from copy import deepcopy
from .workflow import ResearchWorkflow
from .inference.convergence import snapshot
from .utils.trace import action_scope


class PlanGraphWorkflow(ResearchWorkflow):
    def __init__(self, *args, presearch_ask=False, completion_check=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.presearch_ask = presearch_ask
        if completion_check is None:
            completion_check = bool(
                self.user
                and self.config.stopping_rule == "joint"
                and getattr(self.user.actions, "reuse_stable_inputs", False)
            )
        if completion_check and (
            self.config.stopping_rule != "joint"
            or self.user is None
            or not getattr(self.user.actions, "reuse_stable_inputs", False)
        ):
            raise ValueError("completion check requires joint stopping and stable-input reuse")
        self.completion_check = completion_check
        self._completion_certificate = None

    def _should_stop(self, context):
        self._completion_certificate = None
        goals = context.plan.goals
        measured_quiet = (
            context.signals
            and context.signals[-1].round == context.graph.rounds
            and context.signals[-1].quiet
            and context.graph.rounds not in context.unobserved
        )
        if (
            self.completion_check
            and self.user
            and not self.user.pending_answers
            and not context.errors
            and not context.issues
            and measured_quiet
            and context.plan.status == "done"
            and goals
            and all(g.status == "done" for g in goals)
        ):
            # Verify the operative plan being stopped is the one that was assessed.
            current = context.plan.to_dict()
            assessed = deepcopy(self.user.actions.plan)
            current.pop("current_focus", None)
            assessed.pop("current_focus", None)
            if current == assessed:
                certificate = self.user.actions.completion_certificate(
                    self.user.belief, self.user.last, context.graph.rounds
                )
                if certificate is not None:
                    self._completion_certificate = certificate
                    self.recorder.json("completion-check.json", certificate)
                    self.observer.emit(
                        "run.completion_check",
                        "Evidence complete; one unchanged-input closing check passed",
                        **certificate,
                    )
                    return True
        if self.completion_check:
            return False
        return super()._should_stop(context)

    def _stop_reason(self, context):
        if self._completion_certificate is not None:
            return "complete evidence and no valuable Ask; one unchanged-input closing check"
        return super()._stop_reason(context)

    def _initialize(self, query):
        context = super()._initialize(query)
        if not self.presearch_ask or not self.user:
            return context
        from .models import Plan, PlanGoal
        from .user.estimation import EstimationRequest

        actions = self.user.actions
        # Derive a provisional plan from already generated task dependencies. No
        # external evidence, additional planning model call, or assumed jurisdiction.
        deliverables = list(
            dict.fromkeys(r["deliverable"] for r in getattr(actions, "factor_coverage", []))
        )
        context.plan = Plan(
            [
                PlanGoal(f"initial-{i + 1}", "Find evidence for: " + d)
                for i, d in enumerate(deliverables)
            ],
            "Check applicability conditions before specific external research.",
        )
        actions.plan = context.plan.to_dict()
        interval = getattr(actions, "ask_interval", 1)
        # Initial opportunity replaces, rather than adds to, the original budget.
        actions.max_ask_assessments = (self.config.max_rounds + interval - 1) // interval
        corpus = context.graph.compact_corpus()
        with action_scope(self.observer, "user.presearch", round=0):
            with self.user.turn([], self.recorder, 0, context.projection.to_dict()) as turn:
                turn.audit["presearch"] = True
                turn.estimation_request = EstimationRequest(
                    query=query,
                    context=self.user.explicit_context,
                    corpus=corpus,
                    projection=context.projection.to_dict(),
                    stage="initial",
                )
                assessment = self.user.evaluate(turn)
                if assessment.action == "ask":
                    answer = self.user.request_answer(turn)
                    if answer is not None:
                        self.user.update_answer(turn, answer)
                        self.user.evaluate(turn, after_answer=True)
            if "error" in turn.audit:
                context.issues.append(
                    {
                        "stage": "user.presearch",
                        "round": 0,
                        "status": "failed",
                        "message": turn.audit["error"],
                    }
                )
        context.user_context = self.user.context()
        if getattr(actions, "factor_contracts", None) is not None:
            self.recorder.json("initial-factor-contracts.json", actions.factor_contracts)
        if getattr(actions, "factor_initialization_audit", None) is not None:
            self.recorder.json("initial-factor-audit.json", actions.factor_initialization_audit)
        self.observer.emit(
            "user.presearch.completed",
            "Initial Ask opportunity completed before external research",
            asked=bool(turn.audit.get("question")),
            opportunity_budget=actions.max_ask_assessments,
        )
        return context

    def _before_answer(self, context, assessment):
        # Commit the valid pre-answer view, but never count it as a quiet round.
        state = assessment.research_state
        if state.get("ask_evaluated", True) and not state.get("actual_graph_stale"):
            self._update_projection(context)
            context.user_snapshot = snapshot(
                self.user.belief, assessment, getattr(self.user.actions, "factor_status", None)
            )
            self.observer.emit(
                "convergence.baseline",
                "Saved valid pre-answer graph and user baseline; not a stopping observation",
                round=context.graph.rounds,
            )

    def _update_only_round(self, context):
        if not self.user:
            return False
        state = getattr(self.user.last, "research_state", {})
        pending = self.user.pending_answers
        directions = state.get("shared_graph", {}).get("next_research", [])
        if pending or directions:
            # Invalidate readiness, not all previously completed evidence goals.
            # The researcher revises affected goals before deciding which tools to use.
            revision = {
                "previous_plan_status": context.plan.status,
                "actual_answers": [{"question": a["question"], "text": a["text"]} for a in pending],
                "candidate_directions": list(directions),
                "directions_stale": bool(state.get("actual_graph_stale")),
            }
            # Reuse the existing updater explanation, not another planning call.
            # It is model interpretation; pending actual answers still take precedence.
            update = next(
                (
                    o
                    for o in reversed(self.user.belief.observations)
                    if o.get("kind") == "reestimate"
                ),
                None,
            )
            if update:
                revision["user_update_interpretation"] = {
                    "source": "model",
                    "round": update.get("round"),
                    "explanation": update.get("explanation", ""),
                }
            context.plan.status = "researching"
            context.feedback["plan_revision"] = revision
            self.observer.emit(
                "plan.reopened",
                "Revise evidence goals from actual answers before selecting research actions",
                round=context.graph.rounds,
                revision=revision,
            )
            return False
        if context.plan.status != "done":
            return False
        # Never mistake an absent/failed assessment for evidence that research is done.
        ready = (
            self.user.last is not None
            and state.get("ask_evaluated", True)
            and not state.get("actual_graph_stale")
            and "shared_graph" in state
            and not state["shared_graph"].get("next_research")
        )
        if not ready:
            return False
        self.user.actions.plan = context.plan.to_dict()
        corpus = context.graph.compact_corpus()
        fallback = deepcopy(self.user.last)
        with action_scope(self.observer, "user.update_only", round=context.graph.rounds):
            with self.user.turn(
                corpus["claims"], self.recorder, context.graph.rounds, context.projection.to_dict()
            ) as turn:
                turn.audit["update_only"] = True
                assessment = self.user.evaluate(turn)
                if assessment.action == "ask":
                    self._before_answer(context, assessment)
                    answer = self.user.request_answer(turn)
                    if answer is not None:
                        self.user.update_answer(turn, answer)
                        self.user.evaluate(turn, after_answer=True)
            if "error" in turn.audit:
                context.issues.append(
                    {
                        "stage": "user.update_only",
                        "status": "failed",
                        "message": turn.audit["error"],
                    }
                )
                if fallback is not None:
                    fallback.research_state.update(
                        ask_evaluated=False,
                        actual_graph_stale=True,
                        reason="Update-only round failed; prior view retained for reporting only",
                    )
                    self.user.last = fallback
        context.user_context = self.user.context()
        if self.user.last is not None:
            self._update_projection(context)
        self.observer.emit(
            "research.skipped",
            "Decision update used existing evidence; no research request",
            round=context.graph.rounds,
            merged_answers=False,
        )
        return True

    def _update_user(self, context, batch):
        self.user.actions.plan = context.plan.to_dict()
        super()._update_user(context, batch)

    def _observe_round(self, context, *, observed=True):
        if self.user.last is not None:
            state = self.user.last.research_state
            if state.get("ask_evaluated") is False:
                error = state.get("ask_assessment_error")
                if error:
                    context.issues.append(
                        {
                            "stage": "ask.assessment",
                            "round": context.graph.rounds,
                            "status": "failed",
                            "message": error,
                        }
                    )
                context.unobserved.append(context.graph.rounds)
                self.observer.emit(
                    "round.unobserved",
                    "Actual graph updated; fresh Ask assessment required before joint stopping",
                    round=context.graph.rounds,
                    reason=state["reason"],
                )
                return None
        return super()._observe_round(context, observed=observed)

    def _refresh_projection(self, context):
        # Each particle builds its own graph; no common-node prerequisite or full mapping.
        pass

    def _update_projection(self, context):
        if self.user.last is None:
            return
        state = self.user.last.research_state
        if state.get("actual_graph_stale"):
            context.narrative = None
            return
        shared = state["shared_graph"]
        nodes = shared["concepts"]
        ids = [f"view-{i}" for i in range(len(nodes))]
        value = {
            "mode": "argument",
            "concepts": [
                {
                    "id": ids[i],
                    "title": n["title"],
                    "parent_id": None if n["parent"] is None else ids[n["parent"]],
                    "takeaway": "",
                }
                for i, n in enumerate(nodes)
            ],
            "root_concept_id": next(ids[i] for i, n in enumerate(nodes) if n["parent"] is None),
            "claim_links": [],
            "pending": list(context.graph.claims),
            "user_context": self.user.context(),
        }
        context.graph.set_projection(value)
        world = state["world_change"]
        first = self.user.actions.previous_graph is None
        context.narrative = (
            first or world["changed"],
            {
                "observed": True,
                "method": "plan-graph semantic comparison (LLM heuristic)",
                "first_round": first,
                "reason": world["reason"],
                "next_research": shared["next_research"],
            },
        )
        self.user.actions.previous_graph = deepcopy(shared)
        self.user.actions.previous_plan = deepcopy(context.plan.to_dict())
        self.observer.emit(
            "projection.aggregated",
            "Updated actual research graph independently of Ask scoring",
            concepts=len(nodes),
            world_changed=context.narrative[0],
            next_research=shared["next_research"],
        )

"""The complete research pipeline. Components own mechanics; this file owns order."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field

from .config import WorkflowConfig
from .context import RunContext
from .graph import WorldGraph
from .graph.base import BaseProjector
from .graph.feedback import feedback, plan_diagnostic
from .graph.structure import aggregate_induction, apply_to_projection, narrative_effect
from .inference.convergence import consecutive, observe, snapshot
from .inference.convergence_audit import capture, candidate
from .models import Plan
from .recorder import RunRecorder
from .researcher.base import BaseResearcher
from .user.role import UserRole
from .user.estimation import EstimationRequest
from .writer.base import BaseWriter
from .outputs import finish_run
from .utils.logging import NullObserver
from .utils.trace import action_scope


@dataclass
class RunResult:
    query: str
    plan: Plan
    graph: WorldGraph
    feedback: dict
    termination: str
    rounds: int
    errors: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)

    @property
    def status(self):
        return "degraded" if self.errors or self.issues else "ok"


class ResearchWorkflow:
    def __init__(
        self,
        researcher: BaseResearcher,
        *,
        projector: BaseProjector | None = None,
        writer: BaseWriter | None = None,
        user: UserRole | None = None,
        config: WorkflowConfig | None = None,
        recorder: RunRecorder | None = None,
        observer=None,
        user_context: str = "",
        convergence_auditor=None,
    ):
        self.researcher, self.projector, self.writer, self.user = (
            researcher,
            projector,
            writer,
            user,
        )
        self.config = config or WorkflowConfig()
        self.recorder = recorder or RunRecorder("reports/run")
        self.observer = observer or NullObserver()
        self.user_context = user_context
        self.convergence_auditor = convergence_auditor

    def run(self, query: str) -> RunResult:
        with action_scope(self.observer, "research.run"):
            context = self._initialize(query)
            termination = "budget exhausted"
            research_requests = 0
            update_only_rounds = 0

            for round_no in range(context.graph.rounds + 1, self.config.max_rounds + 1):
                context.graph.rounds = round_no
                errors_before, issues_before = len(context.errors), len(context.issues)
                context.narrative = None
                self.observer.emit(
                    "round.started",
                    f"Round {round_no}/{self.config.max_rounds} · gaps={len(context.feedback['gaps'])}",
                    round=round_no,
                    gaps=len(context.feedback["gaps"]),
                )

                # Search → consolidate C → save evidence before any slow interaction.
                update_only = self._update_only_round(context)
                if update_only:
                    update_only_rounds += 1
                    from .researcher.base import ResearchBatch

                    batch = ResearchBatch(None, "Update-only decision round: no research request.")
                    added = {"added_claims": 0, "added_evidence": 0, "update_only": True}
                else:
                    research_requests += 1
                    request = context.research_request(
                        self.config.max_rounds, self.user.context() if self.user else ""
                    )
                    batch = self.researcher.research(request)
                    added = self._ingest(context, batch)
                    self.recorder.research_checkpoint(
                        context.graph, context.plan, batch.raw_response, context.feedback
                    )

                # Show → re-estimate axes/parameters → E → optional Ask → E again → G.
                observed = update_only and self.user.last is not None
                if self.user and batch.response is not None:
                    self._update_user(context, batch)
                    if self.projector:
                        self._update_projection(context)
                    observed = True
                if self.user:
                    self._observe_round(context, observed=observed)
                    if self.convergence_auditor:
                        self._audit_convergence(
                            context,
                            valid=(
                                observed
                                and self.user.last is not None
                                and len(context.errors) == errors_before
                                and len(context.issues) == issues_before
                            ),
                        )

                self._record_round(context, batch, added)
                if self._should_stop(context):
                    termination = self._stop_reason(context)
                    self.observer.emit("run.terminating", f"Stopping: {termination}")
                    break
            else:
                self.observer.emit("run.terminating", "Stopping: round budget exhausted")

            # Final projection/report are outside the exploration and stopping policy.
            self._flush_pending_answers(context)
            finish_run(
                context, termination, self.projector, self.writer, self.recorder, self.observer
            )
            result = RunResult(
                query,
                context.plan,
                context.graph,
                context.feedback,
                termination,
                context.graph.rounds,
                context.errors,
                context.issues,
            )
            self.recorder.json(
                "run-summary.json",
                {
                    "rounds": result.rounds,
                    "termination": termination,
                    "decision_rounds": result.rounds,
                    "research_requests": research_requests,
                    "update_only_rounds": update_only_rounds,
                    "status": result.status,
                    "errors": result.errors,
                    "issues": result.issues,
                    "stopping_rule": self.config.stopping_rule,
                    "signals": [item.to_dict() for item in context.signals],
                    "unobserved_rounds": list(context.unobserved),
                    "coupled_convergence_audits": context.convergence_audits,
                    "coupled_convergence_candidate": candidate(
                        context.convergence_audits, self.config.convergence_rounds
                    ),
                },
            )
            self.observer.emit(
                "run.finished",
                f"Research finished · {result.rounds} rounds · {len(result.graph.claims)} claims",
                termination=termination,
                errors=len(result.errors),
                status=result.status,
            )
            return result

    def _update_only_round(self, context):
        return False

    def _before_answer(self, context, assessment):
        pass

    def _flush_pending_answers(self, context):
        if not self.user:
            return
        stale_graph = bool(getattr(self.user.last, "research_state", {}).get("actual_graph_stale"))
        if not self.user.pending_answers and not stale_graph:
            return
        corpus = context.graph.compact_corpus()
        previous_assessment = self.user.last
        with action_scope(self.observer, "user.finalize"):
            with self.user.turn(
                corpus["claims"], self.recorder, context.graph.rounds, context.projection.to_dict()
            ) as turn:
                turn.audit["final_pending_flush"] = True
                if self.user.pending_answers:
                    self.user.reestimate(
                        turn,
                        EstimationRequest(
                            query=context.query,
                            context=self.user.explicit_context,
                            corpus=corpus,
                            projection=context.projection.to_dict(),
                            stage="final",
                        ),
                    )
                self.user.evaluate(turn, after_answer=True)
            if "error" in turn.audit:
                context.issues.append(
                    {"stage": "user.finalize", "status": "failed", "message": turn.audit["error"]}
                )
                # Reuse the last actual view for reporting; this is not a new
                # convergence assessment. Pending answers remain explicit context.
                self.user.last = previous_assessment
            context.user_context = self.user.context()
            if self.projector and self.user.last is not None:
                self._update_projection(context)

    def _initialize(self, query):
        self.observer.emit(
            "run.started", f"Research started · up to {self.config.max_rounds} rounds"
        )
        self.recorder.start()
        if self.user:
            self.user.initialize(query, self.user_context)
            self.recorder.belief(self.user.belief)
        return RunContext(
            query,
            WorldGraph(query),
            user_context=self.user_context,
            user=self.user.state if self.user else None,
        )

    def _ingest(self, context, batch):
        context.errors.extend(batch.errors)
        if batch.response is not None:
            context.plan = batch.response.plan
            added = context.graph.ingest(
                batch.response.claim_blocks, context.plan, context.graph.rounds
            )
            context.stable_count = context.stable_count + 1 if added["added_claims"] == 0 else 0
            unresolved = batch.response.unresolved
        else:
            added = {
                "added_claims": 0,
                "added_evidence": 0,
                "duplicate_evidence": [],
                "merged_claims": [],
            }
            context.stable_count = 0
            unresolved = None
        # Preserve the existing feedback timing/rules during the structural migration.
        context.feedback = feedback(context.graph, context.plan, added, unresolved)
        context.diagnostic = plan_diagnostic(context.graph, context.plan, added, unresolved)
        return added

    def _update_user(self, context, batch):
        corpus_claims = context.graph.compact_corpus()["claims"]
        claims = (
            corpus_claims
            if self.config.e_step_all_claims
            else corpus_claims[-self.config.user_claim_limit :]
        )
        with action_scope(self.observer, "user.step", round=context.graph.rounds):
            with self.user.turn(
                claims, self.recorder, context.graph.rounds, context.projection.to_dict()
            ) as turn:
                self.user.expose(turn)
                self.user.reestimate(
                    turn,
                    EstimationRequest(
                        query=context.query,
                        context=self.user.explicit_context,
                        corpus=context.graph.compact_corpus(),
                        research=[asdict(block) for block in batch.response.claim_blocks],
                        projection=context.projection.to_dict(),
                        shown_claim_ids=turn.audit["shown_claim_ids"],
                    ),
                )
                context.user_context = self.user.context()
                # Pi: rebuild the argument structure from the whole corpus BEFORE the E step
                # judges it. The E step can only assign claims to existing branches, so judging
                # the initial plan-goal view would freeze that view as the argument tree.
                if self.projector:
                    self._refresh_projection(context)
                    turn.projection = context.projection.to_dict()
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
                    "stage": "user",
                    "round": context.graph.rounds,
                    "status": "failed",
                    "message": turn.audit["error"],
                }
            )
        context.user_context = self.user.context()

    def _refresh_projection(self, context):
        """Pi: full re-projection of the argument structure for the current user state."""
        try:
            with action_scope(self.observer, "projection.refresh", round=context.graph.rounds):
                result = self.projector.project(context.graph, context.user_context)
                context.graph.set_projection(result.projection.to_dict())
            for issue in result.issues:
                context.issues.append(
                    {
                        "stage": "projection",
                        "round": context.graph.rounds,
                        "status": result.status,
                        "message": issue,
                    }
                )
        except Exception as exc:
            context.errors.append(f"round {context.graph.rounds} projection failed: {exc}")
            self.observer.emit(
                "projection.fallback",
                "Keeping prior view after projection failure",
                round=context.graph.rounds,
            )

    def _update_projection(self, context):
        # The E step owns the view: vote the per-sample induced structures into one view, on top
        # of the structure Pi just refreshed. A branch that only a minority of the posterior keeps
        # disappears, which is how a relevance change (e.g. the user rules out a region) shows up.
        induction = getattr(self.user.state, "last_induction", None) if self.user else None
        if induction is not None and context.projection.mode == "argument":
            try:
                with action_scope(
                    self.observer, "projection.aggregate", round=context.graph.rounds
                ):
                    # Vote over the *same* posterior points the E step just judged. Re-sampling
                    # here silently produced a different sample set (stratified quadrature vs
                    # `expectation_samples`), and the vote then had nothing to aggregate.
                    samples = list(getattr(self.user.last, "samples", None) or [])
                    before = context.projection.to_dict()
                    # One aggregation answers both questions: what the view is, and what this
                    # round's own material did to its shape. No extra model call.
                    new_claims = {
                        cid
                        for cid, claim in context.graph.claims.items()
                        if claim.created_round == context.graph.rounds
                    }
                    aggregated, _, moved, detail = narrative_effect(
                        induction, before, samples, new_claims
                    )
                    context.narrative = (moved, detail)
                    value = apply_to_projection(before, aggregated, set(context.graph.claims))
                    context.graph.set_projection(value)
                branches = {c["id"] for c in before["concepts"] if c.get("parent_id") is not None}
                dropped = sorted(branches - aggregated.active)
                self.observer.emit(
                    "projection.aggregated",
                    f"View rebuilt by posterior vote · {len(aggregated.active)} branches kept · "
                    f"{len(aggregated.links)} links · {len(dropped)} dropped"
                    + (
                        f" · this round moved the narrative ({detail['new_claims']} new claims)"
                        if moved
                        else " · narrative unchanged by this round"
                    ),
                    round=context.graph.rounds,
                    kept=sorted(aggregated.active),
                    dropped=dropped,
                    links=len(aggregated.links),
                    narrative_moved=moved,
                )
                return
            except Exception as exc:
                context.issues.append(
                    {
                        "stage": "projection",
                        "round": context.graph.rounds,
                        "status": "fallback",
                        "message": f"structure aggregation failed: {exc}",
                    }
                )
                self.observer.emit(
                    "projection.fallback",
                    f"Structure aggregation failed; falling back to the editor: {exc}",
                    round=context.graph.rounds,
                )
        try:
            with action_scope(self.observer, "projection.update", round=context.graph.rounds):
                result = self.projector.project(context.graph, context.user_context)
                context.graph.set_projection(result.projection.to_dict())
            for issue in result.issues:
                context.issues.append(
                    {
                        "stage": "projection",
                        "round": context.graph.rounds,
                        "status": result.status,
                        "message": issue,
                    }
                )
        except Exception as exc:
            context.errors.append(f"round {context.graph.rounds} projection failed: {exc}")
            self.observer.emit(
                "projection.fallback",
                "Keeping prior view after user projection failure",
                round=context.graph.rounds,
            )

    def _record_round(self, context, batch, added):
        self.recorder.round(
            {
                "round": context.graph.rounds,
                "prompt": batch.prompt,
                "raw_response": batch.raw_response,
                "plan": context.plan.to_dict(),
                "ingest": added,
                "feedback": context.feedback,
                "graph_diagnostic": context.diagnostic,
                "graph": context.graph.to_dict(),
                "error": batch.error,
                # This round's signal, not the most recent one: after an unobserved round `signals[-1]`
                # is the *previous* round's, which made a failed round look like a repeat of a good one.
                **(
                    {
                        "coupled_convergence": next(
                            (
                                item
                                for item in reversed(context.convergence_audits)
                                if item["round"] == context.graph.rounds
                            ),
                            None,
                        )
                    }
                    if self.convergence_auditor
                    else {}
                ),
                "signals": next(
                    (
                        item.to_dict()
                        for item in reversed(context.signals)
                        if item.round == context.graph.rounds
                    ),
                    None,
                ),
            }
        )
        self.recorder.graph(context.graph)
        self.observer.emit(
            "graph.updated",
            f"Corpus updated · +{added.get('added_claims', 0)} claims · +{added.get('added_evidence', 0)} evidence · "
            f"{len(context.feedback['gaps'])} gaps · stable={context.stable_count}/{self.config.stable_rounds}",
            round=context.graph.rounds,
            claims=len(context.graph.claims),
            evidence=len(context.graph.evidence),
            sources=len(context.graph.sources),
            gaps=len(context.feedback["gaps"]),
            stable_count=context.stable_count,
        )
        diagnostic = context.diagnostic
        self.observer.emit(
            "plan.diagnostic",
            f"Plan diagnostic · done={sum(g['status'] == 'done' for g in diagnostic['goals'])}/{diagnostic['goal_count']} · "
            f"new claims={diagnostic['new_claims_this_round']} · unresolved={diagnostic['unresolved_count']}",
            round=context.graph.rounds,
            diagnostic=diagnostic,
        )

    def _audit_convergence(self, context, *, valid):
        current = capture(
            context.graph.rounds,
            context.graph.to_dict(),
            self.user.belief.to_dict(),
            self.user.last.to_dict() if self.user.last else {},
            valid=valid,
        )
        audit = self.convergence_auditor.assess(
            context.convergence_snapshot, current, context.query, self.user.explicit_context
        )
        context.convergence_audits.append(audit)
        context.convergence_snapshot = current
        self.recorder.model_call("convergence-audit.jsonl", audit)
        self.observer.emit(
            "convergence.shadow",
            "Coupled EM convergence audit (shadow only)",
            round=context.graph.rounds,
            world=audit["world"]["status"],
            user=audit["user"]["status"],
            candidate=candidate(context.convergence_audits, self.config.convergence_rounds),
        )

    def _observe_round(self, context, *, observed=True):
        """Record what this round moved on each side, and in which quadrant it landed.

        Convergence is judged from these observations, never from a single side's counter.
        """
        assessment = self.user.last if self.user else None
        if not observed or assessment is None:
            # Record it loudly. A round the joint rule cannot judge must never be readable as a
            # quiet one -- and a failed research response leaves `user.last` holding the previous
            # round's assessment, which would otherwise be scored as a stale, quiet signal.
            context.unobserved.append(context.graph.rounds)
            self.observer.emit(
                "round.unobserved",
                "Round produced no user-side observation; the joint rule cannot judge it",
                round=context.graph.rounds,
                reason="no research response" if not observed else "user step failed",
            )
            return None
        current = snapshot(
            self.user.belief, assessment, getattr(self.user.actions, "factor_status", None)
        )
        # An unmeasured narrative side counts as movement: never converge on missing data.
        narrative = (
            context.narrative
            if context.narrative is not None
            else (
                True,
                {"observed": False, "reason": "this round produced no structure observation"},
            )
        )
        signals = observe(
            context.graph.rounds,
            context.user_snapshot,
            current,
            narrative,
            float(getattr(assessment, "disagreement", 0.0)),
        )
        context.signals.append(signals)
        context.user_snapshot = current
        context.narrative = None
        self.observer.emit(
            "round.signals",
            f"Round {signals.round} signals · {signals.quadrant} · narrative={signals.narrative} "
            f"estimate={signals.estimate} disclosure={signals.disclosure}",
            round=context.graph.rounds,
            signals=signals.to_dict(),
        )
        return signals

    def _stop_reason(self, context):
        if self.user is None or self.config.stopping_rule == "legacy":
            return "joint stable: Pi plan done and graph stable"
        return (
            f"joint stable: {self.config.convergence_rounds} consecutive rounds moved neither "
            f"the narrative nor the user ({self.config.stopping_rule} rule)"
        )

    def _should_stop(self, context):
        if self.user and self.user.pending_answers:
            return False
        if self.user is None:
            return (
                context.plan.status == "done" and context.stable_count >= self.config.stable_rounds
            )
        if self.config.stopping_rule == "legacy":
            # The shipped rule, kept verbatim so it stays a faithful baseline for comparison.
            last = self.user.last
            if last is None or getattr(last, "action", "research") == "ask":
                return False
            dispersion = float(getattr(last, "disagreement", 1.0))
            return (
                dispersion < self.config.convergence_dispersion
                and context.stable_count >= self.config.stable_rounds
            )
        if not context.signals or context.signals[-1].round != context.graph.rounds:
            return False
        return (
            consecutive(context.signals, self.config.stopping_rule)
            >= self.config.convergence_rounds
        )

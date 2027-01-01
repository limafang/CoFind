"""User state and individual turn operations; workflow controls their ordering."""

from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from ..belief.state import UserBelief
from ..utils.logging import NullObserver
from ..utils.trace import trace_context
from ..prompts.user import render_user_context
from ..recorder import RunRecorder
from .base import BaseUserModel
from .channel import BaseUserChannel, CallbackUserChannel
from .state import UserState
from .estimation import EstimationRequest, axis_changes


@dataclass
class UserTurn:
    claims: list[dict]
    projection: dict | None
    recorder: RunRecorder
    audit: dict
    changed: bool = False
    estimation_request: EstimationRequest | None = None


class UserRole:
    def __init__(
        self,
        actions: BaseUserModel,
        belief: UserBelief | None = None,
        *,
        channel: BaseUserChannel | None = None,
        research_value: float = 0.05,
        observer=None,
        merge_answer_updates=False,
    ):
        self.actions = actions
        self.state = UserState(belief)
        self.channel = channel or CallbackUserChannel()
        if self.channel.source not in {"human", "simulator"}:
            raise ValueError("invalid answer source")
        self.research_value = research_value
        self.observer = observer or NullObserver()
        self.merge_answer_updates = merge_answer_updates

    @property
    def pending_answers(self):
        return [
            o
            for o in self.belief.observations
            if o.get("kind") == "answer" and o.get("pending_estimation")
        ]

    @property
    def belief(self):
        return self.state.belief

    @belief.setter
    def belief(self, value):
        self.state.belief = value

    @property
    def last(self):
        return self.state.last_assessment

    @last.setter
    def last(self, value):
        self.state.last_assessment = value

    @property
    def explicit_context(self):
        return self.state.explicit_context

    @explicit_context.setter
    def explicit_context(self, value):
        self.state.explicit_context = value

    @property
    def shown_ids(self):
        return self.state.shown_ids

    @property
    def answer_source(self):
        return self.channel.source

    def initialize(self, query: str, context: str):
        self.state.query = query
        self.explicit_context = context
        if self.belief is None:
            self.belief = self.actions.initialize(query, context)
        self.belief.validate()

    def context(self) -> str:
        context = render_user_context(
            self.explicit_context,
            self.belief,
            self.last,
            previous_support=self.state.previous_branch_support,
        )
        if self.pending_answers:
            context += "\n【尚未合并到分布的新回答】以下实际回答立即生效，优先于旧假设和旧研究计划；不要将旧分布视为回答后的估计。"
            for answer in self.pending_answers:
                context += f"\n问：{answer['question']}\n答：{answer['text']}"
        if getattr(self.last, "research_state", {}).get("actual_graph_stale"):
            context += "\n【研究图尚未刷新】旧图仅供参考；本轮真实回答立即生效，覆盖旧图中冲突的假设和探索方向。"
        return context

    @contextmanager
    def turn(self, claims, recorder, round_no, projection=None):
        audit = {
            **trace_context.get(),
            "round": round_no,
            "before": self.belief.to_dict(),
            "claims": [c["id"] for c in claims],
        }
        turn = UserTurn(claims, projection, recorder, audit)
        try:
            yield turn
        except Exception as exc:
            # Keep successful earlier substeps and preserve any actual answer in the audit.
            audit["error"] = str(exc)
            self.last = None
            self.observer.emit(
                "user.failed",
                "User step failed; convergence remains unverified",
                round=round_no,
                error_type=type(exc).__name__,
            )
        finally:
            audit["after"] = self.belief.to_dict()
            recorder.user_step(audit, self.belief)

    def expose(self, turn: UserTurn):
        unseen = [c for c in turn.claims if c["id"] not in self.shown_ids]
        turn.audit["shown_claim_ids"] = []
        if unseen and self.channel.show(unseen):
            ids = [c["id"] for c in unseen]
            self.shown_ids.update(ids)
            turn.audit["shown_claim_ids"] = ids
            self.belief.observations.append(
                {"kind": "exposure", "claim_ids": ids, "source": self.channel.source}
            )

    def reestimate(self, turn: UserTurn, request: EstimationRequest):
        turn.estimation_request = request
        estimate = self.actions.reestimate(deepcopy(self.belief), request)
        candidate = self.belief.with_estimate(estimate.parameters)
        merged_answers = len(self.pending_answers)
        for observation in candidate.observations:
            if observation.get("kind") == "answer" and observation.get("pending_estimation"):
                observation["pending_estimation"] = False
        changes = axis_changes(self.belief, candidate)
        key = "after_answer_reestimate" if request.stage == "answer" else "reestimate"
        turn.audit[key] = {
            "stage": request.stage,
            "source": "model",
            "explanation": estimate.explanation,
            "axis_changes": changes,
            "before": self.belief.estimation_parameters(),
            "after": candidate.estimation_parameters(),
            "corpus_claim_ids": [c["id"] for c in request.corpus.get("claims", [])],
            "shown_claim_ids": list(request.shown_claim_ids),
            "merged_pending_answers": merged_answers,
        }
        removed_axes = [asdict(a) for a in self.belief.axes if a.id in changes["removed"]]
        candidate.observations.append(
            {
                "kind": "reestimate",
                "source": "model",
                "round": turn.audit["round"],
                "stage": request.stage,
                "explanation": estimate.explanation,
                "axis_changes": changes,
                "removed_axes": removed_axes,
                "answer": request.answer,
            }
        )
        candidate.revision += 1
        self.belief = candidate
        self.last = None
        self.state.last_induction = None
        self.observer.emit(
            "user.reestimated",
            "User distribution re-estimated before sampling",
            stage=request.stage,
            round=turn.audit["round"],
            axes=len(candidate.axes),
            axis_changes=changes,
        )

    def evaluate(self, turn: UserTurn, *, after_answer=False):
        evaluate = (
            getattr(self.actions, "evaluate_after_answer", self.actions.evaluate)
            if after_answer
            else self.actions.evaluate
        )
        if turn.audit.get("final_pending_flush"):
            evaluate = getattr(self.actions, "evaluate_final", evaluate)
        self.last = evaluate(self.belief, turn.claims, self.research_value, turn.projection)
        turn.audit["after_answer_assessment" if after_answer else "assessment"] = (
            self.last.to_dict()
        )
        self.state.last_induction = getattr(self.last, "induction", None)
        # Keep last round's branch support so the next context can report *growth*, not just level.
        self.state.previous_branch_support = dict(self.state.branch_support)
        self.state.branch_support = dict(getattr(self.last, "branch_support", {}) or {})
        turn.audit["assessment_belief_revision"] = self.belief.revision
        if not after_answer:
            self.observer.emit(
                "user.assessed",
                f"User E-step: {self.last.action}",
                round=turn.audit["round"],
                disagreement=self.last.disagreement,
                ask_value=self.last.ask_value,
                research_value=self.last.research_value,
                gate=getattr(self.last, "research_state", {}).get("version", "legacy"),
                decision_threshold=getattr(self.last, "research_state", {}).get(
                    "net_gain_threshold", max(0, self.last.research_value)
                ),
            )
        return self.last

    def request_answer(self, turn: UserTurn):
        question = self.last.question.text
        turn.audit["question"] = question
        turn.audit["answer_source"] = self.answer_source
        turn.recorder.observation(question, None, self.answer_source)
        answer = self.channel.ask(question)
        turn.audit["real_answer" if self.answer_source == "human" else "simulated_answer"] = answer
        if answer and answer.strip():
            turn.recorder.observation(question, answer, self.answer_source)
            return answer
        self.observer.emit(
            "user.ask.deferred", "Question remains unanswered", round=turn.audit["round"]
        )
        return None

    def update_answer(self, turn: UserTurn, answer: str):
        question = turn.audit["question"]
        if not answer or not answer.strip():
            return
        if turn.estimation_request is None:
            raise ValueError("answer update requires the current research estimation context")
        # An actual answer is an observation even if subsequent model estimation fails.
        observation = {
            "kind": "answer",
            "question": question,
            "text": answer,
            "source": self.answer_source,
            "round": turn.audit["round"],
        }
        if self.merge_answer_updates:
            observation["pending_estimation"] = True
        self.belief.observations.append(observation)
        self.belief.revision += 1
        turn.recorder.belief(self.belief)
        if self.merge_answer_updates:
            turn.audit["answer_update_deferred"] = {
                "reason": "merge with next research update",
                "pending_answers": len(self.pending_answers),
            }
            self.last = None
            self.state.last_induction = None
            turn.changed = True
            self.observer.emit(
                "user.answer.recorded",
                "Answer active in research context; distribution update pending",
                round=turn.audit["round"],
                pending_answers=len(self.pending_answers),
            )
            return
        request = replace(
            turn.estimation_request,
            stage="answer",
            answer=observation,
            projection=turn.projection or turn.estimation_request.projection,
        )
        self.reestimate(turn, request)
        turn.changed = True

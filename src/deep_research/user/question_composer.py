"""Compose before committing an Ask action; omission does not invent a belief update."""

import json
from dataclasses import replace
from deep_research.user.role import UserRole
from deep_research.utils.json import extract_json
from deep_research.utils.trace import action_scope
from ..inference.factor_status import can_ask, conditional_assumptions
from ..inference.decision_rules.repair import generate_validated
from ..inference.decision_rules.schema import RuleValidationError
from ..prompts.decision_rules import QUESTIONS_PROMPT as PROMPT


def validate_items(raw, selected):
    if not isinstance(raw, dict):
        raise RuleValidationError(["Question output must be an object"])
    items = raw.get("items")
    if not isinstance(items, list) or len(items) > len(selected):
        raise RuleValidationError(["Invalid question item count"])
    ids = []
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            raise RuleValidationError(["items require factor_ids and question"])
        if (
            "factor_ids" not in item
            and isinstance(item.get("factor_id"), str)
            and item["factor_id"].strip()
        ):
            item = dict(item, factor_ids=[item["factor_id"].strip()])
        if not {"factor_ids", "question"} <= item.keys():
            raise RuleValidationError(["items require factor_ids and question"])
        if (
            not isinstance(item["factor_ids"], list)
            or not item["factor_ids"]
            or any(not isinstance(x, str) for x in item["factor_ids"])
        ):
            raise RuleValidationError(["factor_ids must be nonempty strings"])
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise RuleValidationError(["Empty question"])
        ids += item["factor_ids"]
        normalized.append(item)
    if len(ids) != len(set(ids)) or not set(ids) <= set(selected):
        raise RuleValidationError(["Unknown or duplicate factor IDs"])
    return normalized


class LLMQuestionRole(UserRole):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("merge_answer_updates", True)
        super().__init__(*args, **kwargs)

    def initialize(self, query, context):
        super().initialize(query, context)
        self.actions.bind_belief(query, context, self.belief)

    def context(self):
        if self.belief is not None and hasattr(self.belief, "factors"):
            from ..prompts.user import render_user_context

            return render_user_context(self.explicit_context, self.belief, self.last)
        context = super().context()
        blocked = conditional_assumptions(self.belief.factors) if self.belief else []
        if blocked:
            context += (
                "\nUnavailable private conditions (model interpretation; alternatives are hypotheses, not confirmed facts): "
                + json.dumps(blocked, ensure_ascii=False)
            )
        return context

    def prepare_question(self):
        factors = {f["id"]: f for f in self.belief.factors}
        original = list(self.last.question.axis_ids)
        cooldown = getattr(self.actions, "_ask_cooldown", ())
        selected = [i for i in original if i not in cooldown and can_ask(factors[i]["status"])]
        payload = dict(
            query=self.state.query,
            initial_context=self.explicit_context,
            selected_factors=[
                {
                    k: factors[i][k]
                    for k in [
                        "id",
                        "description",
                        "options",
                        "known_conditions",
                        "reason",
                        "status",
                    ]
                    if k in factors[i]
                }
                for i in selected
            ],
            history=[
                dict(question=o["question"], answer=o["text"])
                for o in self.belief.observations
                if o.get("kind") == "answer"
            ],
            visible_findings=getattr(self.actions, "shown_findings", []),
        )
        attempts = []
        items = []
        text = ""
        if selected:
            payload["history"] = [
                {"role": role, "content": x[field]}
                for x in payload["history"]
                for role, field in [("assistant", "question"), ("user", "answer")]
            ]
            payload["visible_findings"] = [x["statement"] for x in payload["visible_findings"]]
            request = (
                PROMPT
                + "\nInput:\n```json\n"
                + json.dumps(payload, ensure_ascii=False)
                + "\n```\n\nOutput:\n"
            )
            with action_scope(
                self.observer, "user.question.compose", prompt_version="questions.plain.v1"
            ):
                text = self.actions.model.run(request).strip()
            if not text or text.startswith(("{", "```")):
                raise ValueError("Expected plain question text or NONE")
            if text != "NONE":
                # Metadata only. Never let this classifier write or change the user-facing message.
                def call(prompt, retry):
                    with action_scope(
                        self.observer,
                        "user.question.compose",
                        prompt_version="questions.coverage.v1",
                    ):
                        return self.actions.model.run(prompt)

                def validate(raw):
                    ids = raw.get("asked") if isinstance(raw, dict) else None
                    if (
                        not isinstance(ids, list)
                        or not all(isinstance(x, str) and x in selected for x in ids)
                        or len(ids) != len(set(ids))
                    ):
                        raise RuleValidationError(["asked must be a list of distinct selected IDs"])
                    return dict(asked=[i for i in selected if i in ids])

                align = (
                    "Identify which factors the given message actually asks the user to supply. "
                    "Include paraphrases or merged questions. Exclude factors merely acknowledged or unasked. "
                    'Return JSON only {"asked":["f01"]} using the supplied IDs. Do not rewrite the message.\n'
                    + json.dumps(
                        dict(message=text, factors=payload["selected_factors"]), ensure_ascii=False
                    )
                )
                result = generate_validated(call, align, extract_json, validate)
                attempts = result["rule_validation_attempts"]
                if result["asked"]:
                    items = validate_items(
                        dict(items=[dict(factor_ids=result["asked"], question=text)]), selected
                    )
        included = [i for item in items for i in item["factor_ids"]]
        skipped_ids = [i for i in original if i not in included]
        if skipped_ids and hasattr(self.actions, "mark_skipped_factors"):
            try:
                self.actions.mark_skipped_factors(skipped_ids, self.belief)
            except TypeError:
                self.actions.mark_skipped_factors(skipped_ids)
        self._question_audit = dict(
            template=self.last.question.text,
            selected_ids=original,
            items=items,
            skipped_ids=skipped_ids,
            validation_attempts=attempts,
        )
        self.last.research_state["question_composition"] = self._question_audit
        self.last.research_state["selected_axis_ids"] = included
        skipped_set = set(skipped_ids)
        for row in self.last.research_state.get("question_scores", []):
            fid = row["axis_id"]
            row["selected"] = fid in included
            if fid in skipped_set:
                row["cooldown_blocked"] = True
                row["expected_gain"] = 0.0
                if row.get("important", True):
                    row["research_selected"] = True
                    row["research_score"] = row.get("clear_gain", 0.0) * max(
                        1.0 - row.get("rho", 0.5), 0.5
                    )
        if not items:
            self.last.action = "research"
            self.last.question = None
            self.last.ask_value = 0.0
            self.last.research_state.update(
                action="research", question=None, empty_question_skipped=True
            )
            return False
        self.last.question = replace(
            self.last.question, text=text, axis_id=included[0], axis_ids=included
        )
        self.last.research_state.update(question=text, question_style="plain.v1")
        return True

    def request_answer(self, turn):
        if self.last.question is None:
            raise RuntimeError("Empty question must route before budget debit")
        asked_ids = list(self.last.question.axis_ids)
        turn.audit["question_composition"] = self._question_audit
        self.actions.first_ask_consumed = True
        answer = super().request_answer(turn)
        if answer is not None and hasattr(self.actions, "mark_asked_factors"):
            self.actions.mark_asked_factors(asked_ids)
        return answer

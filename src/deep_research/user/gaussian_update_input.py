"""Separate newly arrived evidence/answers from already processed context."""

from copy import deepcopy


def build_update_input(request, belief, latest_summary=()):
    # Immediate answer updates can retain the preceding research request.
    new_evidence = (
        [
            b["claim"]
            for b in request.research
            if isinstance(b.get("claim"), str) and b["claim"].strip()
        ]
        if request.stage == "research"
        else []
    )
    prior_evidence = list(latest_summary)
    answers = [o for o in belief.observations if o.get("kind") == "answer"]
    pending = [o for o in answers if o.get("pending_estimation")]
    if pending:
        new = pending
        prior = [o for o in answers if not o.get("pending_estimation")]
    elif request.stage == "answer" and request.answer:
        new = [request.answer]
        prior = list(answers)
        # Only remove the matching appended observation, not an old answer.
        if prior and prior[-1] == request.answer:
            prior.pop()
    else:
        new, prior = [], answers

    def qa(items):
        return [dict(question=o["question"], answer=o["text"]) for o in items]

    payload = dict(
        query=request.query,
        user_info=request.context,
        current_distribution=deepcopy(belief.factors),
        update_stage=request.stage,
        new_user_answers=qa(new),
        new_evidence=new_evidence,
        prior_answers=qa(prior),
        prior_evidence=prior_evidence,
    )
    return payload, list(new_evidence if new_evidence else prior_evidence)

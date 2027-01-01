"""Tool-free review of new answers against existing research sufficiency."""

from copy import deepcopy
import json
from deep_research.models import Plan
from deep_research.utils.json import extract_json

PROMPT = """Review whether new actual user answers invalidate the sufficiency of the existing external research plan.
This is planning only: you have no search tools. Do not invent evidence or user facts.
Use supplied plan assessments, existing findings, and researches_completed. Distinguish private missing records from external evidence gaps.
Reopen the plan (sufficient=false) whenever new user answers introduce or narrow concrete jurisdiction, entity/legal form, budget/horizon limits, regulatory/safety/compliance boundaries, or concrete option tradeoffs whose primary authoritative sources, exact rules, or commensurable comparisons have NOT yet been verified in existing_findings (especially when researches_completed <= 1).
Do NOT mark sufficient=true merely because broad background findings could be stretched into generic conditional advice.
Only return sufficient=true, plan=null if all original deliverables AND the concrete constraints from new_answers are already backed by specific, authoritative evidence in existing_findings, and no consequential external verification gap remains.
Do not reopen just because private documents or preferences remain unavailable. Do not add report-writing or ask-user goals.
If a consequential external gap remains, return sufficient=false and the revised full plan with status=researching,
at least one todo/doing evidence goal targeting the missing primary/authoritative checks, and existing valid goals/evidence preserved. No new evidence is acquired here.
A previously incomplete plan can only be marked sufficient if its existing goals are already all done; otherwise revise it.
Return JSON {sufficient:boolean,reason:string,plan:null|{goals:[{id,text,status,assessment}],current_focus,status}}.
Example 1 (sufficient): {"sufficient":true,"reason":"The new answer only says private records are unavailable; the existing supported conditional branches remain applicable.","plan":null}.
Example 2 (reopen): {"sufficient":false,"reason":"The user confirmed a specific jurisdiction and risk constraint, but existing findings only cover general background and lack primary statutory rules and concrete comparisons.","plan":{"goals":[{"id":"g1","text":"Existing completed background goal","status":"done","assessment":"Covered general background."},{"id":"g2","text":"Verify primary jurisdiction-specific regulations, liability/compliance conditions, and concrete cost/option comparisons for the confirmed constraints","status":"todo","assessment":"Not yet researched."}],"current_focus":"Verify primary jurisdiction-specific rules and comparisons","status":"researching"}}.
"""


def review(model, payload):
    raw = model.run(PROMPT + "\n" + json.dumps(payload, ensure_ascii=False))
    x = extract_json(raw)
    if (
        type(x.get("sufficient")) is not bool
        or not isinstance(x.get("reason"), str)
        or not x["reason"].strip()
    ):
        raise ValueError("invalid plan sync verdict")
    old = payload["plan"]
    if x["sufficient"]:
        if (
            old.get("status") != "done"
            or not old.get("goals")
            or any(g["status"] != "done" for g in old["goals"])
        ):
            raise ValueError("cannot certify unfinished plan")
        plan = Plan.from_dict(deepcopy(old))
    else:
        plan = Plan.from_dict(x["plan"])
        if (
            plan.status != "researching"
            or not plan.goals
            or all(g.status == "done" for g in plan.goals)
        ):
            raise ValueError("reopened plan requires unfinished evidence goal")
    return plan, x, raw

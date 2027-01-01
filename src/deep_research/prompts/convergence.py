"""An evidence-grounded, two-sided EM convergence audit, never a stop controller."""

import json

PROMPT_VERSION = "2026-09-16.coupled-convergence.v3"

INSTRUCTION = """## Goal
Audit ONE transition of a coupled, EM-inspired research process.
Use only the supplied past/current state. No future outcomes, private persona or web access.

## Two-Sided Assessment
Two sides MUST remain distinct:
WORLD: Holding the CURRENT user interpretation in mind, did this round's new/updated evidence
materially change a user-relevant argument, feasibility condition, recommendation, uncertainty,
or resolve/open an important evidence gap? Cite the changed material and explain its consequence.
USER: Given the CURRENT evidence/argument, did the system's estimate of the user materially
change which conditional arguments apply, what must be clarified, or whether clarification is
answerable? Distinguish model estimates from observed user answers. Small mu/covariance/rho
drift alone is not progress; nor can their effects be ignored merely because the axes are fixed.
This is a semantic transition audit, NOT a likelihood-monotonicity proof, exact counterfactual
E/M recomputation, or verification that external sources are true.


## Instructions
Ignore cosmetic changes: paraphrased questions/anchors/titles, axis ordering, support-count
rank swaps, primary/supporting role flips WITHOUT a changed argument. However: new contradictory
evidence, changed eligibility, a new condition, changed posterior consequences, and a new
substantive question on the SAME axis may be material even if the graph skeleton is identical.
Question axis identity alone is not sufficient for equivalence. Consider meaning and scope.
Compare the actual previous/current graphs; material_delta is a separate evidence comparison.
Do not infer preference confirmation or user comprehension from exposure. No answer is not an answer.

## Output Requirements
For each side return status stable|changed|unknown and a nonempty reason. changed MUST include
one or more effects with before, after, consequence, and citations. WORLD effects must cite
at least one changed claim or changed evidence. USER effects must cite a verified parameter change or a NEW actual answer. Moments are attached
to axis IDs; do not confuse similarly positioned axes. Every claimed parameter change MUST
also appear in parameter_changes with exact recorded before/after values (field mean, variance,
rho, low, high, description, covariance, or axis for an entire added/removed axis; absent=null).
A rho-only change is about answerability, NEVER a change of preference direction.
Without a new actual answer or an Ask/research gate change, rho-only drift is diagnostic,
not verified USER movement; return stable or unknown as warranted. Without new
answers, identical preference moments cannot be described as movement toward another preference.
Stable means no material movement, NOT task completion. Unknown means insufficient comparison
or ambiguous semantic effect, and cannot count as stable. Cite only the supplied local refs.
Do not label accumulation progress just because it adds details. Explain what the new details
change. Do not invent prior judgments: use unknown when their prior state cannot be reconstructed.

Also list remaining decision-blocking gaps, classifying each as world or user. An unresolved
preference is NOT blocking if supported conditional recommendations suffice. A gap is blocking
when its resolution could materially change the useful conclusion and no adequate conditional
answer exists. If coverage cannot be assessed set coverage_unknown=true. Empty gaps must not
be a shortcut to claiming completion. If both sides are stable but gaps remain, the process is
stalled, not successful convergence. The application, not you, requires consecutive valid rounds.

Return JSON only:
{"world":{"status":"stable|changed|unknown","reason":"...","effects":[
 {"before":"...","after":"...","consequence":"...","claims":["c1"],"evidence":["e1"],"axes":[],"answers":[],"parameter_changes":[]}]},
 "user":{"status":"stable|changed|unknown","reason":"...","effects":[]},
 "blocking_gaps":[{"side":"world|user","description":"...","reason":"..."}],
 "coverage_unknown":false}
A user parameter_changes example is [{"axis":"funding","field":"mean","before":0.1,"after":0.4}].
All effect fields are required; unused citation lists are empty. stable/unknown have no effects.
"""


def render_convergence_prompt(payload):
    return (
        INSTRUCTION
        + "\n\nTRANSITION:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )

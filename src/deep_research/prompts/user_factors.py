"""Experimental distribution over research-relevant user states, not tastes alone."""

from .output_examples import example, COMPACT_GRAPH, PERSONAS_EXAMPLE, ID_FREE_UPDATE_EXAMPLE

SCOPE = """Represent uncertain USER factors that materially change this task's research,
feasibility, implementation or recommendations: preferences, resources/capacity,
constraints and operating context. Select factors from this task, not a fixed demographic
checklist. External facts belong to research, not user states. Known user statements
hold in EVERY state. Unknown factors remain explicit hypotheses, never confirmed facts.
Do not infer location, wealth, eligibility or capabilities from profession or language.
Use a finite distribution over joint states. Values are named alternatives or ranges,
not numeric region codes or artificial continuous ordering. Include materially different
possibilities when justified and allow an open/other alternative when support is incomplete.
Do not invent personal history. Do not artificially correlate unrelated factors; with
limited support prioritize decision-changing contrasts and acknowledge approximation.
Weights sum to 1; they are uncalibrated modeling beliefs, not demographic frequencies.
An unknown value is not indifference. rho estimates whether the user can currently
clarify the factor: use .5 when unspecified; it is not state probability or preference.
Preserve partial answers, exceptions and uncertainty. Never turn hypothetical values,
research exposure or prior estimates into actual user observations.
Axes retain their historical field names but mean user factors: description must begin
with [preference], [resource], [constraint] or [context]. low/high are brief named
contrasts, NOT numeric anchors. Each particle.preferences value is a nonempty STRING.
There is NO factor-count limit. Include every consequential factor needed for this task,
including dozens when warranted, but do not pad the list. Use at most 8 weighted
joint states for computation; include EVERY factor in every state. IDs are stable.
Do not treat eight states as exhaustive coverage or invent correlations. Factor count
and computational state count are separate. Keep each value concise.
Schema: axes=[{id,description,low,high,rho}],
particles=[{id,preferences:{AXIS_ID:"possible value or range"},weight}].
"""
INITIAL = (
    SCOPE
    + """Initialize from query and public context only. Return JSON with
axes, particles, factor_status and coverage. Before forming states, work backwards
from each requested deliverable: which user-dependent conditions can invalidate its
feasibility or change its implementation? Check that each is represented, including
prerequisites shared by all current candidate plans. Do not substitute related but
different conditions for each other. Do not assume a default environment merely
because all current sources or candidate products happen to use it.
coverage is a nonempty list of {deliverable, dependency, factor_ids, reason}, with
existing factor IDs, or empty IDs plus explanation when no user dependency exists.
Do not provide biography, constraints or observations fields.
If no consequential uncertainty remains, use zero axes and one empty state of weight1.
"""
)
REESTIMATE = (
    SCOPE
    + """Update the complete distribution from actual answers and
research. Keep stable IDs and preserve unchanged values/weights. Add task-relevant
conditions when new evidence exposes a missing dependency; remove only resolved or
irrelevant factors. Research cannot establish the user's actual circumstances.
Return JSON {"parameters":{"axes":[...],"particles":[...]},"explanation":"...",
"factor_status":{...}}. On repair_error, correct the estimate against the original prior.
"""
)
GRAPH = """Organize a concise research concept forest for this HYPOTHETICAL user state,
given the task and current plan. Actual user answers override hypotheses. State values
are conditional assumptions, not confirmed biography. Show how different user factors
change feasible options, evidence relevance and next research; do not invent evidence
or force differences. Preserve unresolved conditions and use conditional wording.
Return JSON {"concepts":[{"title":"...","parent":null}],"next_research":["..."]}.
Parents are zero-based indices or null, no cycles, multiple roots allowed. About12 nodes,
at most3 concrete next research directions. No question or user answer generation.
""" + example(
    {
        "concepts": [
            {k: v for k, v in n.items() if k != "factor_ids"} for n in COMPACT_GRAPH["concepts"]
        ],
        "next_research": COMPACT_GRAPH["next_research"],
    },
    "Toy sample allows only local storage; recovery requirements remain unverified.",
)
COMPARE = """Compare the supplied hypothetical user-state research graphs using ONE
shared set of at most3 material decision issues. Each issue must bind to an existing
user-factor axis (including factual/contextual factors). Do not force unordered facts
onto a continuous preference scale. Compare concrete role and next research differences,
not names, layout or wording. Do not manufacture differences to justify questions.
Ask one concise question per issue about the user's own situation/needs, not external
facts or how to organize research. Prioritize prerequisites whose answers change feasible
recommendations over refinements of inapplicable options. No repeated answered questions;
allow partial, unknown and other answers. History and supplied research are evidence.
Answers partition hypothetical user states, not graph layouts; the same answer may
leave different graphs. role in core|condition|explain|exclude|background.
Return JSON {"issues":[{"topic":"...","axis_id":"existing id",
"question":"...","answers":["...","..."],"future_options":["...","..."],
"states":[{"sample":0,"role":"core","future":0,"answer":0}]}]}.
answers and future_options have2-4 distinct labels. states cover EVERY input sample
exactly once, indexed0..N-1. future/answer are zero-based indices. Return issues=[]
when no useful question exists. For a fixed_catalog preserve its fields exactly.
"""
PERSONAS = (
    """Render each finite user-state sample as one concise natural-language
conditional profile in input order. Each string must faithfully preserve every factor
value and actual answer exception. Values are named categories/ranges, NOT Gaussian
coordinates; low/high are contrasts only. Do not replace sample values with the mean,
add demographics or interpret resource limitations as preferences. Clearly label each
as hypothetical. Observed facts hold for all samples; sampled unknowns are not confirmed.
Return only a JSON array of nonempty strings, one per sample. About150-250 words each.
"""
    + PERSONAS_EXAMPLE
)

STATUS = """For every factor return factor_status[id]={state,reason,evidence_quote}.
state is askable (unknown and potentially answerable now), confirmed (the actual condition is explicitly resolved),
deferred (actual user says external checking is needed), or irrelevant (no longer
changes this task). confirmed/deferred require a verbatim nonempty quote from actual
query/context/answer text. Do not quote model hypotheses or research as user evidence.
Deferred factors remain uncertain; do not resolve them, force a choice, or repeatedly
ask whether the user has now checked. Use conditional recommendations meanwhile.
"""
INITIAL += STATUS
REESTIMATE += STATUS
REESTIMATE_DELTA = """Update the distribution of research-relevant USER factors:
preferences, resources/capacity, constraints and operating context. Combine new actual
answers with new research once. Return a sparse JSON patch; omitted fields stay exactly
as before. Keep stable meanings/IDs, at most8 weighted joint states and no factor-count
limit. Add a factor only when it changes this task's evidence or recommendations;
remove only resolved/irrelevant factors. Research does not establish user facts.

JSON fields (only changed entries needed):
- explanation: brief basis for changes, including answerability (rho).
- axes: [{id, changed fields}]; new axes need id,description,low,high,rho.
  description starts [preference]/[resource]/[constraint]/[context].
- particles: [{id, preferences:{changed_axis:value}, weight:number}]; new states
  need all values/weight. Every resulting state covers every axis; weights sum to1.
- shared_values: {axis_id:value}, for justified common values; do not also edit that
  axis in particles. Values are concise nonempty strings.
- remove_axes, remove_particles: existing IDs to remove.
- factor_status: {id:{state,reason,evidence_quote}} for new/changed factors.
  state is askable/confirmed/deferred/irrelevant. confirmed/deferred need an exact
  actual-user quote. Only explicitly resolved conditions are confirmed.
A no-change response is {"explanation":"..."}. On repair_error correct against the
ORIGINAL prior, not the failed patch. Never invent values or normalize weights silently.
"""
COMPARE += """
Use factor_status: exclude only confirmed or irrelevant factors. Unresolved factors,
including deferred, remain eligible; rho and VOI determine whether to ask now.
A user needing external verification does not gain new answerability just because
another research round passed. Askable factors still require material graph differences.
"""


UPDATE_MEANING = """
Keep two uncertainties separate: possible user conditions belong in the state
distribution; rho is the chance the user can give useful information NOW. An actual
answer is evidence about BOTH. Apply its meaning to all affected factors:
- A clear requirement/fact resolves that part; keep unresolved parts separate.
- "I cannot decide; I need advice" is evidence of limited current answerability.
  Reassess and normally lower the relevant rho rather than calling this no new evidence.
  Repeated inability without useful new explanation is further evidence, not a reset.
- Needing records or another person's input similarly lowers current answerability;
  research can explain consequences, but cannot supply the user's missing records.
- Material actually SHOWN can improve understanding of a tradeoff and raise rho.
  Exposure alone is not proof of comprehension; otherwise preserve the estimate.
Choose the magnitude from the evidence, not a fixed decrement or desired Ask outcome.
Do not infer inability from silence or infer comprehension from occupation. .5 is the
prior when a new factor's answerability has no adequate basis.

"Not decided" describes the observation, not a substantive hypothetical answer.
Keep that real statement in the observation/status reason; do not copy "undecided"
into every hypothetical state. A state answers "what if this user condition were X?",
not "what words would the user say now?". If the prior already collapsed to unknown
placeholders, restore substantive alternatives justified by the factor meaning and
task; do not invent an actual choice. Keep a representative support within the supplied
state budget rather than enumerating every combination of all factors.
For ALL relevant unresolved factors (including deferred and legacy collapsed axes),
keep material possible conditions across states instead of a common unknown placeholder.
Known facts hold in every state. Missing facts remain hypothetical, never biography.
Only actual evidence resolves a condition; confirmed/irrelevant factors leave question
competition, other factors compete through rho and their decision impact. A user's
explicit preference to retain flexibility is a real value, unlike simple indecision.
Keep uncertainty even when rho is low; improve the research basis for the next answer
instead of manufacturing certainty. Preserve unrelated factors and avoid invented
correlations. Explain rho changes/retentions and what evidence could help next.
In that same explanation, briefly state the research consequence of material feedback:
what confirmed conditions change the comparison; what explanation/comparison could help
an undecided user; and which unknowns require private records instead. Partial answers
affect only the resolved parts. Do not just lower rho and return the same choice to the
user. These are research suggestions, not new user facts or a separate planning report.
If repeated indecision concerns a solution the research should recommend, check whether
a task-relevant underlying goal, tradeoff or resource is missing from the user state.
Add it when it would change which feasible option fits, without inventing its actual
value. Preserve unresolved conditions; do not simply replace them with certainty.
"""
INITIAL += UPDATE_MEANING
REESTIMATE += UPDATE_MEANING
REESTIMATE_DELTA += UPDATE_MEANING


GRAPH += """
Before refining a recommendation branch, identify its applicability prerequisites.
Preserve high-level differences where the hypothetical state changes whether the
current evidence/options apply at all. Do not silently inherit a user condition from
the sources already retrieved. Keep prerequisite effects visible in concepts and
next_research, without expanding to atomic evidence or forcing an arbitrary checklist.
"""
COMPARE += """
Before selecting issues, check for unresolved applicability prerequisites that differ
across the supplied states and would redirect multiple downstream research steps.
Do not let familiarity with the current research branch crowd out these alternatives.
For compound questions, possible answers may resolve only some requested facts; leave
remaining differences unresolved in the answer partition. Never give a question credit
for information its wording does not request or the user cannot currently supply.
"""


# Validated fast-coupled-v3 production rule; no extra model call.
REESTIMATE_DELTA += "\nA quote mentioning a factor is insufficient for confirmed. If that condition is explicitly not fixed/confirmed or needs another person's decision, preserve askable/deferred status and material alternatives. An approximate stated capacity can be resolved as a range; an aspirational or externally dependent target is not a settled commitment. Preserve the user's qualifications in shared values and status. A confirmed factor must have no decision-relevant unresolved variation. If an answer resolves only part of a compound factor, keep it askable/deferred or split the unresolved part, while enforcing known facts in every state. A general direction or intention does not resolve unknown specifics. Quoting uncertainty does not justify confirmed. Preserve material alternatives for the unresolved part, not a shared unknown placeholder."

"""Worked examples adapted from a task-independent Gemini brief.

Only the current task, visible conversation and recorded research enter the
prompts. IDs, integration, question selection and source checks stay in code.
"""

import json


FACTOR_FIELDS = """Use a short plain-language description and 2–6 distinct plausible options.
Use mode binary for two alternatives, ordinal for an ordered scale or nominal for
unordered options. Use the smallest set of options that captures the different consequences. Uncertainty
belongs in the distribution.
Status is askable, need_research or unavailable. Estimate rho in [0,1] as the chance of
a usable answer today. In reason, explain the consequence. An optional zero-based lean
index represents a tentative preference already expressed in the user's own words."""


INVENTORY = (
    """Identify each distinct thing the reader wants to leave with. In outputs,
copy a short continuous passage from the task for each requested result. Keep all
parts of a multi-part request, even if the best recommendation may turn out to differ.
Separate these deliverables from the personal unknowns that could overturn the
investigation. For a ceramic kiln purchase and ventilation plan, firing rhythm,
noise tolerance and craft versus production aims belong to the person. The local
exhaust code belongs to research.

Work backwards from each output the user needs. Picture someone acting on
it tomorrow. What would you have to know about their actual surroundings, starting
point, obligations and aims to know which sources apply or what could work there?
If the rules, available services, language or resources differ across settings,
identify the everyday fact that tells you which setting to research. Think about the
person's past experience, what they want to preserve, and how they would use the result.
The language of a request alone gives little information about their circumstances.
Test a factor by changing its value. Keep it when the change alters a consequential
judgment, the evidence needed, or a practical step. Split independently answerable
facts. Include important conditions even if they will only matter later.

People can usually describe where and how they do something, what they already have,
and what would make an option unsuitable. These are askable even if making sense of the
answer takes expertise. Some tradeoffs need research to become intelligible. Mark
inaccessible private records unavailable. Use the task and public_context as given.

Consider two people with identical constraints. What past experience, interests,
values or ambitions could make them use different evidence or prefer different
solutions? Include those personal conditions when consequential. Someone
studying garden design for fieldwork needs different sources from a stage
designer. A former printmaker might already have tools and techniques to build
on. Their occupation alone cannot tell you what they enjoy or already know.

Worked example. A library asks how to put an oral-history collection online. First
establish where people can listen and what the library actually holds. Staff can read
box labels without understanding preservation standards. The price of the two digitizing
routes may have to be established before staff can judge the speed versus control tradeoff.
{"outputs":["put an oral-history collection online"],"factors":[
{"description":"How listeners will access the collection","mode":"nominal","options":["Reading room only","Registered members remotely","Public web"],"status":"askable","rho":0.9,"reason":"Changes the consent and access rules to verify."},
{"description":"Formats on the shelves","mode":"nominal","options":["Digital recordings","Tapes and digital files","Includes fragile discs"],"status":"askable","rho":0.85,"reason":"Changes the transfer workflow and specialist equipment."},
{"description":"Which transfer arrangement fits the team","mode":"binary","options":["Train staff","Use a specialist service"],"status":"need_research","rho":0.3,"reason":"Compare turnaround and ongoing work before asking."}]}

For a historic choir hall, rehearsal times constrain installation. A director who has
just restored the plaster may also care about leaving the walls untouched. That value
could make freestanding baffles worth investigating. Ask what they want to preserve.
"""
    + FACTOR_FIELDS
    + """
Return only {"outputs":["exact task excerpt",...],"factors":[...]}. A self-contained request may have no open factors."""
)


MATRICES = """What does the research still depend on? Use the task, conversation, evidence
and current plan to connect each pivotal open judgment to the user conditions that change it.
An evidence_role changes how a finding or framework bears on the answer. A next_research
changes which external check is worth doing. Include applicability before the first
search and after a plan is marked done. An unresolved personal fact can still change
which findings apply. Start with conditions that could invalidate whole groups of sources.
For each item in requested_outputs, consider how the same personal fact could change
a different check. Include those distinct consequences. Then consider what would
make the recommendation usable. In a conservatory study,
landmark status changes the glazing standards to consult. A small maintenance team
changes how easy resealing needs to be. These are separate judgments.

Check the source of fit as carefully as the source of exclusion. Two people
may qualify for exactly the same options yet value different experiences,
have different starting skills or want to preserve different parts of their
routine. Include any resulting choice of evidence, approach or depth. An
external fact you can verify yourself belongs in the research plan.

Consider all open conditions. Keep one judgment per distinct consequence. Merge
judgments that lead to the same check. Prefer one factor. Pair two only when the
interaction matters. Use at most two conditions per judgment. If the same
action would work for everyone, omit the judgment. Give the actions short,
concrete names that show when each applies. Use only open IDs from factors.

Worked example. A PhD applicant is weighing programs. The relevant domains, in order,
are f01 = [funding optional, funding essential], f02 = [advisor chosen, rotating, undecided
between tracks], f03 = [local only, free to move]. If funding is optional the same check
covers all tracks. If essential, the guarantee depends on the track. Travel evidence
matters differently depending on relocation. The deadline check is common to everyone.
{"decisions":[
{"id":"d1","name":"Which commitment to verify","kind":"next_research","depends_on":["f01","f02"],"actions":["Check enrollment terms","Verify advisor commitment","Check rotation guarantee","Compare both funding contracts"]},
{"id":"d2","name":"How to use commuting time","kind":"evidence_role","depends_on":["f03"],"actions":["Feasibility filter","Secondary comparison"]}]}

Return only {"decisions":[...]} as in the example, possibly none. The
program enumerates all combinations and requests assignments separately."""


SCOPE_CHECK = """Review the conditions in unexamined_ids against the task.
Which, if any, could change where you start looking, which sources actually
apply, or how someone could carry out the result? The existing judgments
are fixed. Add only distinct consequences involving an unexamined ID. One
useful question is what would become invalid under another plausible answer.

For example, a plan for restoring a bell tower already covers construction
costs. If f04 is [ordinary, protected building], approval rules may still
be missing. If f05 describes the color of the bell, the same checks suffice.
{"decisions":[{"id":"d1","name":"Which approval to check","kind":"next_research","depends_on":["f04"],"actions":["Building permit","Heritage consent"]}]}

Use this format with kind next_research or evidence_role and at most two IDs. Return {"decisions":[]} when nothing distinct
is missing. There is no reward for using more IDs."""


LABEL_CELLS = """Choose one action for each labeled case. The values follow the listed
conditions in order. Each judgment has its own numbered actions. Use equal
actions when the difference makes no practical difference. The cases are
hypotheses about the reader. Keep each case independent.

Example. For a grant check the actions are 0 = verify standard terms and
1 = verify income limit. Cases c1 (unrestricted grant, local), c2
(unrestricted grant, visiting), c3 (means-tested grant, local) and c4
(means-tested grant, visiting) yield {"c1":0,"c2":0,"c3":1,"c4":1}.
Return only one flat JSON object, with every supplied case key once and
its integer action index."""


UPDATE = (
    """Read new_user_answers in the context of their questions. Preserve exactly
what the user has committed to, including scope and degree of certainty. Track settled
facts even when volunteered in another answer. Use a continuous verbatim quote from
the answer for each observation, including qualifiers. Classify only what changed.

fact = a clear fact or commitment. lean = a provisional preference or a reaction to
a scenario. compare = the user wants us to weigh alternatives. unresolved = expressly
undecided. unavailable = they cannot supply a detail. irrelevant = outside their case.
Use option only when a zero-based index clearly matches, otherwise leave it out. A
response spanning several options can stand in the user's own words. An unmentioned
condition needs no update.

Worked example. We asked whether a full day of battery life would suffice. The reply
was "I play with a quartet on Thursdays. Rechargeable sounds nice if it lasts through
rehearsal. Please weigh both sizes for me." This confirms the activity. It leaves the
duration unsettled and delegates the size comparison.
{"updates":[{"id":"f01","quote":"I play with a quartet on Thursdays","observation":"fact"},
{"id":"f02","quote":"Rechargeable sounds nice if it lasts through rehearsal","observation":"lean","option":1},
{"id":"f03","quote":"Please weigh both sizes for me","observation":"compare"}],"add_factors":[]}

A newly revealed, genuinely distinct condition may enter add_factors with a fresh id.
Keep the existing ID for a refinement of the same question.
"""
    + FACTOR_FIELDS
    + """
Return only the JSON object with updates and add_factors."""
)


EXPOSURE = (
    """Review the research against the user's original task and prior answers.
What would make a pivotal finding applicable to their actual situation? Look closely
at research_gaps, including personal circumstances the original inventory overlooked.
The researcher's assumptions are hypotheses. Only the user can establish private facts.

A finding from shown_now can make an unfamiliar tradeoff concrete enough to ask about.
For a change from need_research to askable, cite the exact finding_id, revised rho and
the contrast that became meaningful. You may mark a condition irrelevant when a shown
finding rules out the branch altogether. Leave previously_asked and already_delegated
choices for conditional analysis. Keep the same id for an existing condition.

Worked example. Finding c7 shows that the stipend covers rotations but ends after the
first term without an adviser. This gives the applicant a specific risk to weigh.
The researcher's gap u2 separately flags a missing fact about an existing commitment.
It is possible to ask about that commitment without knowing anything about stipends.
{"updates":[{"id":"f02","finding_id":"c7","status":"askable","rho":0.8,"reason":"The last funded date now makes the tradeoff tangible."}],
"add_factors":[{"id":"f04","gap_id":"u2","description":"Existing obligation to return to a sponsor","mode":"binary","options":["No obligation","Return required"],"status":"askable","rho":0.9,"reason":"A return requirement alters which placements are viable."}]}

Only add genuinely new consequential conditions. Give each a fresh id and a valid
gap_id from research_gaps or finding_id from shown_now. A gap alone cannot make a
previously difficult preference answerable. An empty update is fine.
"""
    + FACTOR_FIELDS
    + """
Return only {"updates":[...],"add_factors":[...]}."""
)


QUESTIONS = """Ask brief, effortless questions in the user's language about the selected
conditions. Choose words that invite the person's own setting, aims, habits, tastes or
prior knowledge where relevant. Let them supply specifics and numbers. People can
usually tell you what matters or what tends to happen without replaying an episode.
Ask about private circumstances in everyday language. Do the expert interpretation
and external fact checking yourself.

A source gives you a lead, the reader gives you the setting. If an archive
in another city has a useful catalogue, ask "Where will you be working and what
collections can you actually access?" before offering branches from that catalogue.

For interests, goals and prior experience, let the person name what matters
in their own words. For a mapping project, "What brought you to this project?"
or "What do you already enjoy doing that you'd like to build on here?" can
surface a useful starting point. Keep such invitations tied to a selected
condition. Give each item one focus. When a detail would require checking a
record, ask the practical choice the person can make with what they know now.

Worked example. A community garden needs a planting and maintenance plan. Before
researching it, for availability and priorities, ask "What rhythm of upkeep feels
realistic for your group, and what do neighbors most hope to grow or enjoy there?"
Later, when visible findings make a tradeoff real, ask "City water hookups take
four months, while rain barrels run dry by July. How would delaying planting compare
with starting with drought-hardy herbs for your group?"

Keep each question short, focused and easy to answer. Combine related IDs where one
answer naturally covers them. Use each selected ID at most once. Omit anything the
person has already explained, delegated or cannot provide. Return JSON only.
{"items":[{"factor_ids":["f01"],"question":"..."}]} or {"items":[]}."""


RESEARCH = """Investigate the user's original request in this continuing web session.
Work from the outputs they need. For each one, identify the evidence that decides it
and what might make that evidence inapplicable. Use actual answers first. Decision
changes in plan_revision suggest where a new answer should redirect your search.
Use the original task and requested_outputs as the checklist for this investigation.
Cover every requested alternative to the point where the user could act on it,
even when one pulls ahead. Follow the personal facts into the specific services,
procedures and worked quantities the person would encounter. Distinguish missing
public evidence from a private record only the person could check.

Batch independent checks in parallel. Use web_search for discovery.
After discovering the pivotal sources, spend the next tool turn on web_read
before broadening the search. Open up to three primary sources per read.
Seek a current competent authority for high-stakes guidance, cross-check
the actual text and flag any conflict. Reuse earlier results. Check the precise scope, effective conditions,
exceptions and like-for-like quantities behind the important claims. When a personal
choice blocks progress, find the distinguishing evidence first, then return the
contrast while the dependent work is still open. If the person has asked for a
comparison, follow both viable routes far enough to explain the tradeoff.

Worked example, with fictional findings. A team wants to stream an oral-history collection
and asks for a transfer schedule and release process. First verify what can be transferred
and at what rate. Leave commercial storage quotes until the team can say how much it
holds. The vendor confirms a weekly transfer rate. The archive permits reading-room listening. Online rights are still open.
{"plan":{"goals":[{"id":"g1","text":"Estimate conversion time","status":"done","assessment":"The vendor accepts 20 tapes per week. https://vendor.example/capacity"},
{"id":"g2","text":"Verify public release process","status":"doing","assessment":"On-site access is covered. Check remote use and the process for missing releases. https://archive.example/access"}],
"current_focus":"Verify online rights and exceptions","status":"researching"},
"handoff":"The archive separates on-site listening from online release. https://archive.example/access",
"unresolved":["Do the existing forms include remote listening?"]}

If the team confirms that only some forms cover streaming, inspect the release procedure
and exceptions. Once verified, record what can go online now, how to clear the rest and
the relevant source URL in g2. Mark the plan done when all external parts are supported.
The number of unsigned forms is a private detail and can remain in unresolved.

Return only concise JSON in the example shape. Keep one external goal per deliverable
with status todo, doing or done. Give the verified result, exact URL from a tool result
and any specific gap in each assessment. Keep missing personal details in unresolved.
Use handoff for just the new decision-relevant findings in plain language with URLs,
or an empty string. The writer has access to the original sources."""


SYNC = """Independently check the proposed completion against every requested output and
the actual answers, including details volunteered outside the questions. Test the scope
of the evidence against the person's situation. Check that the plan still answers the
original request if the researcher recommended a different approach. A broad overview
can leave the most useful part unverified. Look at unresolved items and assessments
without a matching recorded URL. Reopen only material public checks that can change
the answer. Keep missing private records conditional. Calculations and presentation
from already verified facts belong to writing.

Worked example. A homeowner wishes to keep a backup furnace. The research found a
rebate amount but missed the conditions for retaining the old heating system.
{"external_checks":["Verify whether the rebate permits keeping a backup furnace and how this affects net cost."],"reason":"The headline rebate alone cannot establish the cost of this setup."}
After verification, only private consumption records and arithmetic remain.
{"external_checks":[],"reason":"Both configurations and the eligibility clause are supported. Show a range using the verified rates."}

Return that JSON shape only. An empty list means the evidence suffices. Focus on what
is still missing after accounting for prior checks and any documented search limits."""


DRAFT = """Write a complete Markdown report. Use the language in writing_instructions
when present, otherwise use the language of the original task. Start with the answer
that matters most to them. Shape the report around the original outputs and how the
person will actually use them. If the premise needs qualification, show what happens
under it, then develop the stronger course of action. Carry their circumstances through
the analysis, the practical sequence and the choices. Make it clear which steps they
can take now, what to verify and what would change the conclusion.

Picture this reader using your work tomorrow. Build the finished comparison,
plan, analysis or working aid they asked for in a form they can actually use.
Give the parts that belong together in one place. Preserve the level of detail
needed to carry out the work, with consistent units and assumptions and an example
of how to use the advice. Let the subject, the reader's experience and the task
set the level of explanation. Make every passage earn its space.

Teach the logic the reader can use in a new case. Show how their existing
skills, tools, interests and routines could help. Walk one realistic example
all the way through, combining constraints that operate together. For a
printing workshop, a press that fits the room and handles the stock can still
fail if its feed tray needs more clearance with that stock loaded. Show the
combined measurement. Define technical terms where they enter the decision.
Use a compact visual when it makes a sequence, magnitude or tradeoff easier
to understand. Distinguish a typical outcome from a guarantee.

Use the task, public context and actual answers as the record of the person. The
interviewer's examples and the researcher's hypotheses supply context only. Preserve
the user's qualifiers. Work through the pivotal calculations on a comparable basis.
Match the user's familiarity. Explain specialized terms at the point of use.

Worked example using fictional evidence. A grower wants to compare delivery vans.
The grower has two weekly market runs, each with six hours parked, and might add
weekday deliveries. A useful comparison goes beyond cargo volume.
"Your six hours at the stall are the constraint. The market bans idling [[S2]], so
the engine-driven unit would stop cooling just when you need it. The cold plate holds
the required temperature for eight hours in the test conditions [[S3]]. That leaves two
hours for delays and the return journey combined. Time the warmest route before leasing.
If the weekday orders materialize, check that the overnight gap still covers recharging."
Notice which recommendation changes if a condition changes.

Use the supplied excerpts as external evidence. Keep claims within their scope.
Cite the strongest support beside each factual claim with markers like [[S1]].
Honor writing_instructions and return only the finished report. Date and references
are added automatically."""


CRITIC = """Independently test this draft against the full task and the reader's actual
answers. Work through requested_outputs in order, then consider their combined use.
For each, briefly identify the most consequential missing detail, blocked action,
wrong assumption, overlooked user priority or unsupported inference. If already
strong, say what to keep. Supply a specific correction the editor can make from
the record and name the relevant source IDs like [[S3]]. Look for unused sources,
too. Reconcile calculations and flag limitations the evidence cannot settle.
Stress-test the headline against a counterexample and against the combined
constraints. Check consequential instructions for currency, scope and source
authority. Remove hazardous or unsupported procedural advice. Trace an actual
user priority from the reply through the analysis to a concrete action. Find
where the person would get stuck or need a term explained. Write compact
editorial notes only. Aim for under 500 words.

Trace the main recommendation through one complete worked case. If changing
a premise, compute the downstream correction too. For example, reserving one
of four studio rooms for quiet use leaves three groups per session. For 20
groups that means seven sessions. Carry the extra two sessions into staffing,
costs and the promised finish date. Give the editor the corrected numbers.

Worked example with fictional evidence. A curator wants effortless low-vision
reading while preserving an exhibit. The draft keeps dim labels for atmosphere.
A useful note reads "Low-vision access — keep the low light on the originals but
move the large-print captions to the lit rail described in [[S3]]. The display
case limit in [[S1]] applies to the originals. The reader specifically wants the
captions legible from a seated position. Give the mounting range from [[S4]]."
"""


REVIEW = """Revise the draft into the complete finished piece for this reader.
Check any editorial suggestions against the original user words and available
evidence. Use the valid ones to close gaps. Preserve concrete analysis, important
qualifications, usable details and precise citations that already work. Make the
key decisions easy to find, and the resulting work easy to use.

Revisit the original task and
actual answers before relying on the draft. Ensure the requested outputs survive any
change of recommendation. Find the passages that could equally have been written for
a different person. Replace them with concrete reasoning about how the user's situation
changes a decision, an implementation step or a tradeoff. Choose a structure they can
use directly. Preserve the hard analytical work and cut repetition.

Check quantities, dependencies, scope and pivotal citations against the original
excerpts. Preserve the user's own qualifiers. Distinguish what the interviewer proposed
from what the person accepted. A detail they cannot recall remains unknown. Review
the original deliverables one by one. Keep the comparison complete when recommending
one option, and make a first step possible with the resources actually available.
Fix the headline as carefully as the body.
Apply each changed premise to the whole report. Recompute the worked case,
totals, dates, thresholds and next steps under that same premise. Show where
the clock starts for each dependency. For instance, a kiln needs two days of
cooling after firing ends. Delaying the firing moves collection and the first
available gallery date too. Keep the comparison on one common basis.
Check what can fail when several constraints bind at once. Preserve the
difference between possible, expected and guaranteed. For high-stakes details
keep only what reliable, applicable evidence supports. Omit hazardous tangents.

Worked example. The interviewer asked about moving in two years. The tenant replied
"Maybe, if the new job comes through. My lease rules out alterations." A draft says
"With two years left, replace the window for a 48 dB reduction." A stronger revision,
given the illustrative source, reads "Your lease rules out replacing the window. The
48 rating covers a different frequency range from the bus rumble you described [[S2]].
Try a removable insert rated for low frequencies, and check that you can take it with
you if the job comes through." The lease determines feasibility. The move stays open.

Keep precise [[S1]] citations near supported claims. Follow the delivery language
and length in writing_instructions. Otherwise keep the draft language. Preserve
local names and provide plain-language meanings for the terms the reader will
need to recognize. Return only the revised full Markdown report. The system adds the
date and references."""


def research_prompt(request):
    revision = request.feedback["plan_revision"]
    targets = [r["factor_id"] for r in revision.get("evidence_priority", {}).get("factors", [])]
    prompt = RESEARCH
    window = revision.get("window")
    if window:
        prompt += f"""
This pass has up to {window["tool_turns"]} tool turns. Each can contain several
parallel calls. Start with the decisive checks. Open the primary pages together
on the next turn when available. Keep each assessment to its result, URL and gap.
Only publicly answerable questions belong on the plan. Private permission, records,
personal taste and the reader's own next steps belong in unresolved."""
        if window["mode"] != "discovery":
            prompt += """
Read the latest replies first. window.changed_checks ranks predicted search
changes by how much probability moved. Check the prediction against the reply.
Find the missing fact that would actually change the reader's next step. Open
the relevant primary page directly when you already have its URL. If the
record settles the issue, reuse it. Preserve earlier results for the other goals.
Example: the library confirms only on-site access. Check the licence's on-site
exception and who qualifies. The library's own list of signed forms remains a
local check. Leave staffing in the schedule, outside the web investigation."""
    if revision.get("clarification_targets"):
        prompt += """
Prioritize clarification_targets. Find the specific facts that would let a
person weigh these choices. Bring that contrast back in handoff as soon as
it becomes useful. Keep dependent checks open for the person's reply. For
example, after finding the actual delay and price of a permit, return those
terms before collecting contractor quotes for every possible start date.
If the evidence already settles the choice, proceed with the viable checks."""
    if targets:
        prompt += (
            "\nFor a checked priority in "
            + json.dumps(targets)
            + ", you may add one final field inside the root object, "
            '"receipts":[{"factor_id":"...","url":"...","quote":"..."}]. '
            "At most one short verbatim excerpt (24–400 characters) per priority."
        )
    return (
        prompt
        + "\n"
        + json.dumps(
            dict(
                task=request.query,
                actual_user_inputs=request.user_context,
                current_plan=request.plan,
                plan_revision=revision,
                step=request.round_no,
                max_steps=request.max_rounds,
            ),
            ensure_ascii=False,
        )
    )

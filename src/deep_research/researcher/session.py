"""Opt-in session-backed research with a small cross-component handoff.

Search results stay in Pi's session. Legacy claim containers hold handoff messages,
not atomic facts; their counts must not be compared to atomic-corpus experiments.
"""

import json
import re
from ..models import PlannerResponse, Plan, ClaimBlockInput
from ..utils.json import extract_json
from ..utils.trace import action_scope
from .base import ResearchBatch
from .pi import PiResearcher
from ..prompts.output_examples import RESEARCH_EXAMPLE


def session_prompt(request):
    concept_line = (
        f"Current concept view: {json.dumps(request.graph_summary, ensure_ascii=False)}\n"
        if request.graph_summary
        else ""
    )
    return (
        f"""Continue researching in this same session. Previous tool results remain your evidence.
Task: {request.query}
Round: {request.round_no}/{request.max_rounds}
Current user context (actual user inputs and unconfirmed conditions):
{request.user_context}
Current plan: {json.dumps(request.plan, ensure_ascii=False)}
{concept_line}Plan revision inputs: {json.dumps(request.feedback.get("plan_revision", {}), ensure_ascii=False)}

Before choosing search/tool actions, reconcile the plan with actual user feedback.
Tool discipline: `web_search` returns truncated excerpts (`excerpt_only=true`) for discovery only.
Whenever search finds an authoritative primary source (statute, official agency guide, tax/fee
schedule, regulatory text, or key comparison table) governing a core deliverable, call `web_read`
(you may pass `urls: [url1, url2]` to read up to 3 authoritative URLs in one fast call) to verify
exact figures, conditions, and exceptions BEFORE marking that goal `done`.
Check whether the current direction's assumptions and option set still fit the task
and known constraints, not just whether existing goals need more detail. The plan is
revisable: replace, remove, reopen or add goals when feedback changes what is worth
investigating. Reuse valid evidence, but do not preserve a plan structure merely because
it was previously adopted or marked done. If the direction remains appropriate, briefly explain why in current_focus;
otherwise state the redirection and use the revised plan to choose the next check.
Do not manufacture alternative routes or changes without a task/feedback basis.
Existing session evidence may satisfy the check without any new search. Do this within
this research turn; do not add a separate planning report or ask the user again.
Use all material parts of an actual answer, including positive priorities alongside indecision.
Hard constraints limit feasibility; soft priorities can change option ranking and evidence relevance even
when the same options remain feasible. Translate both into what should be compared
or checked without strengthening preferences into requirements. Keep
plausible alternative routes until evidence explains why they are unsuitable.
Before extending a consequential recommendation, check its decisive premise against
the source's date, scope and the user's actual circumstances. A required function does
not by itself establish that one implementation is necessary. If that inference is
unsupported, make verifying it the next research goal instead of building on it.
When a decisive search excerpt truncates key numbers, fee/tax tables, statutory thresholds,
or eligibility exceptions, call `web_read` on that authoritative URL rather than extrapolating
missing conditions from the snippet.

Research only the most consequential unresolved external fact that could change the
recommendation or a necessary user clarification. In round one establish the central
tradeoff; do not survey every product, geography or subtopic before learning relevant
user conditions. Aim for 1-3 targeted queries, at most 4 unless a concrete contradiction
requires another check. Later rounds should normally need 0-2 new queries. These are
guidelines, not a reason to omit a decisive verification. Reuse prior tool results.
Do not search for facts only the user can supply. If current evidence suffices, do not
search merely because another round is available. Mark the plan done when adequate.
Do not generate research notes, an atomic claim inventory, evidence records, or a report.
Only hand off new decision-relevant findings to the separate user/graph components:
2-4 short sentences, normally 100-180 words total, with inline source URLs from actual tool results, preserving
conditions and uncertainty. This is not a recap of session history. Empty handoff is valid.
The handoff is a selection for interaction, NOT the entire research result. Preserve
findings that could change the decision under ANY still-plausible user condition,
including counterevidence, infeasibility, and reasons NOT to ask. Do not filter only
for the currently most likely persona or invent a question opportunity. Keep the
finding, its applicability condition and the unknown user condition together.
Never turn a sampled or inferred user preference into a confirmed constraint. State
applicability conditionally until the user confirms it. Do not present a long-horizon
forecast as a short-horizon guarantee or a comprehensive proof of impossibility.
Before returning, check ALL fields (goal text, status, current_focus, handoff, unresolved)
against the actual user statements. A user condition listed as unresolved must remain
unresolved everywhere; neither a plan nor search results can confirm a user's intent.
If wording has multiple plausible interpretations, retain the alternatives and describe
their different consequences. Do not choose one interpretation just to make the plan
concrete. Goals depending on that choice are conditional, not completed. This consistency
check is internal: do not output a separate checklist or extra reasoning.
Preserve explicitly stated quantities and units exactly; do not turn a clearly stated
annualized target into an unresolved total-return target. Clarify only the genuinely
ambiguous part. A time window of unknown purpose must not be labeled a deployment
window in a goal title or anywhere else. When appropriate describe both holding-period
and deployment-period branches conditionally. The plan is an EXTERNAL RESEARCH plan, not a report-production checklist. Goals describe
which evidence is needed to support each original deliverable. Do not add goals such as
"write the report", "produce recommendations", or "ask the user". A supported conditional
recommendation can be ready even while user-specific choices remain unresolved.
For every goal, keep a concise assessment: the supported conclusion and source/basis,
remaining gap, and whether it prevents a useful answer to that requested deliverable. Reuse unchanged
assessments. Related facts alone do not establish overall feasibility; respect the
scope of the user's limits and the evidence actually checked. Assessments are short
decision-level summaries, not atomic evidence inventories.
Set a goal done when evidence supports a useful answer to its requested deliverable,
not merely the headline recommendation. A missing comparison, procedure, cost basis
or implementation consequence may matter even if it would not change the winning
option. Private indecision does not erase an external-evidence obligation: compare
plausible branches and their consequences without choosing for the user. Explicit
uncertainty is appropriate, but naming an unresearched public question is not answering
it. Prioritize the largest remaining requested evidence gap once the main choice is
supported; do not keep elaborating one eligibility premise while other deliverables
remain shallow. Bounded conditional answers suffice; do not require exhaustive proof.
Set plan.status=done when all deliverables have this support and remaining gaps need
only private information or synthesis. Preserve those gaps in assessments and unresolved.
Check completion against the ORIGINAL requested deliverables, not just your current
goal list: a well-researched subtopic does not cover an entire deliverable. Check the
requested horizon, necessary operating steps and responsible actors across feasible
routes. Add uncovered consequential goals instead of silently narrowing the task.
Do not classify public rates, rules or service-cost ranges as private user facts.
When precise costs need quotes, research defensible ranges and state their scope;
unknown user volumes can be explicit scenario assumptions. Partial cost lines cannot
establish total affordability, and bundled fees must not be counted twice.
A prior done status is provisional: recheck evidence applicability after each new
actual answer. If the answer changes jurisdiction, currency, eligibility, resources,
or another decision condition, verify the relevant external facts before reusing the
old recommendation. Reopen or add evidence goals as needed; generic evidence alone
does not establish local applicability. If no new external gap arises, reuse evidence.
When an actual answer says the user cannot decide or needs advice, research the
comparison or explanation that could help them judge, rather than asking them to
choose the same unexplained option again. A direction saying "choose X first" is not
an external research task: turn it into the evidence comparison that helps choose X,
unless already adequately covered. If only private records or another person's
input can resolve it, retain conditional branches; further web search cannot verify it.
Keep the other original deliverables in view while resolving such a local uncertainty.
Keep plan.status=researching if a decision-critical external evidence gap remains.
Ensure the research evidence goals collectively support all original deliverables,
including implementation and evaluation if requested; distinguish user-information
gaps from external evidence gaps.
Do not inspect or modify local files, access personal accounts, or invent user answers.
Return JSON only:
{{"plan": {{"goals": [{{"id":"g1","text":"...","status":"todo|doing|done","assessment":"Supported conclusion/basis; remaining gap and decision impact"}}],
"current_focus":"...","status":"researching|done"}},
"handoff": "Brief new findings with inline citations, or empty string",
"unresolved": ["Specific remaining condition or evidence gap"]}}
"""
        + RESEARCH_EXAMPLE
    )


def _escape_embedded_word_quote(text, error):
    """One observed syntax defect in narrative values, with no content rewriting.

    Accept only an unescaped quoted word/phrase surrounded by prose in a known
    narrative field. Missing commas, fields, truncated objects and arbitrary JSON
    are not repaired. The full object still has to parse and validate afterward.
    """
    left = error.pos - 1
    if error.msg != "Expecting ',' delimiter" or left < 0 or text[left] != '"':
        raise error
    fields = list(
        re.finditer(
            r'"(?:assessment|current_focus|handoff|text|claim|conclusion|scope|explanation|source_excerpt)"\s*:\s*"',
            text[:left],
        )
    )
    if not fields:
        raise error
    content_start = fields[-1].end()
    # The unexpected quote must still be inside that field, not a later key/value.
    if re.search(r'(?<!\\)"', text[content_start:left]):
        raise error
    inner = re.match(
        r'[^\n"\\]{1,120}"(?=(?:\s+[^\s}\],:]|[.;:!?)\-—]|,\s+[^"]))', text[error.pos :]
    )
    if not inner:
        raise error
    right = error.pos + inner.end() - 1
    return text[:left] + '\\"' + text[left + 1 : right] + '\\"' + text[right + 1 :]


def parse_session_response(raw, on_repair=None):
    repaired = False
    try:
        value = extract_json(raw)
    except ValueError:
        # Observed transport/model formatting defect: unescaped quoted phrases in
        # narrative fields and/or one surplus closing brace. Never accept multiple
        # objects, truncated JSON, or arbitrary trailing text.
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
            text = re.sub(r"\s*```$", "", text).strip()
        # An extra brace after goals can close the plan before its remaining fields.
        text = re.sub(r'(\])\s*}(?=\s*,\s*"(?:current_focus|status)"\s*:)', r"\1", text, count=1)
        for _ in range(16):
            try:
                value, end = json.JSONDecoder().raw_decode(text)
                break
            except json.JSONDecodeError as error:
                text = _escape_embedded_word_quote(text, error)
        else:
            value, end = json.JSONDecoder().raw_decode(text)
        if not isinstance(value, dict) or text[end:].strip() not in ("", "}"):
            raise ValueError("invalid session JSON suffix")
        repaired = True
    if not isinstance(value, dict) or not isinstance(value.get("plan"), dict):
        raise ValueError("session response needs plan object")
    raw_handoff = "" if value.get("handoff") is None else value.get("handoff")
    if not isinstance(raw_handoff, str):
        raise ValueError("session response needs handoff string")
    raw_unresolved = [] if value.get("unresolved") is None else value.get("unresolved")
    if not isinstance(raw_unresolved, list) or not all(isinstance(x, str) for x in raw_unresolved):
        raise ValueError("session unresolved must be string list")
    handoff = raw_handoff.strip()
    # Compatibility boundary only: no invented evidence links or atomic decomposition.
    blocks = (
        [ClaimBlockInput(claim=handoff, synthesis="Session research handoff; not an atomic claim.")]
        if handoff
        else []
    )
    result = PlannerResponse(Plan.from_dict(value["plan"]), blocks, raw_unresolved)
    if repaired and on_repair:
        on_repair()
    return result


class SessionResearcher(PiResearcher):
    def research(self, request):
        prompt = session_prompt(request)
        batch = ResearchBatch(None, prompt)
        try:
            with action_scope(self.observer, "research.expand", round=request.round_no):
                batch.raw_response = self.backend.run(prompt)
            from .session_archive import save_search_results

            save_search_results(self.backend.session_file)
            batch.response = parse_session_response(
                batch.raw_response,
                on_repair=lambda: self.observer.emit(
                    "research.format_repaired",
                    "Repaired bounded narrative JSON quoting or surplus closing brace; content unchanged",
                    round=request.round_no,
                ),
            )
        except Exception as exc:
            batch.error = str(exc)
            batch.errors.append(f"round {request.round_no}: session research failed: {exc}")
        return batch

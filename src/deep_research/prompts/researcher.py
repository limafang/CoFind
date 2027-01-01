from __future__ import annotations

import json
from typing import Any


def render_round_prompt(
    query: str,
    plan: dict[str, Any] | None,
    graph_summary: dict[str, Any],
    feedback: dict[str, Any],
    round_no: int,
    max_rounds: int,
    diagnostic: dict[str, Any] | None = None,
) -> str:
    return f"""You are the Planner in a multi-round deep research process.

## User Query
{query}

## Round {round_no}/{max_rounds}

## Previous Plan
Your previous explicit plan (you own and may revise it):
{json.dumps(plan, ensure_ascii=False, indent=2) if plan else "null (create an initial plan)"}

## Research View
Disposable research-view summary (a bounded projection over the evidence corpus):
{json.dumps(graph_summary, ensure_ascii=False, indent=2)}

## Feedback
Feedback computed from the World Graph:
{json.dumps(feedback, ensure_ascii=False, indent=2)}

## Diagnostic
Deterministic graph diagnostic for the current plan:
{json.dumps(diagnostic or {}, ensure_ascii=False, indent=2)}

## Instructions
Use the available web access tools (`web_search`, and `web_read` when decisive search excerpts truncate statutory scope, tables, rates, or exceptions) to advance the research. Decide independently whether to continue a goal, backtrack, add a goal, or finish. Avoid repeating evidence already covered unless checking a conflict.

Return LOCAL research blocks, not a global graph. Each claim must be one atomic, falsifiable proposition. Each evidence item must represent one source-grounded fact from one source; never combine several URLs into a single evidence item. Preserve comparators and workload assumptions. The system owns global deduplication and a separate user-relative concept tree, which is built after research. Plan goals are research tasks, not mandatory concept headings.

## Output Format
Return JSON only, with exactly these top-level fields:
{{
  "plan": {{"goals": [{{"id": "goal-1", "text": "...", "status": "todo|doing|done"}}], "current_focus": "...", "status": "researching|done"}},
  "claim_blocks": [{{
    "claim": "one atomic proposition",
    "synthesis": "optional short explanation of how the evidence fits together",
    "goal_id": "the current plan goal this block addresses",
    "evidence": [{{
      "content": "one source-grounded fact",
      "source_url": "https://...",
      "source_title": "...",
      "publisher": "...",
      "locator": "optional section/page",
      "relation": "supports|contradicts|qualifies"
    }}]
  }}],
  "unresolved": ["specific uncertainty that remains"]
}}

The claim_blocks field may be empty when no new evidence is needed. A goal_id is only a projection hint and must not be encoded into the claim itself. Do not inspect, write, or modify local files. Do not output Markdown or commentary outside the JSON object."""

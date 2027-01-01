# Task
Given the query and an ordered list of decisions, classify how strongly each decision affects the **final personalized report's quality and usefulness**, using its actions and the descriptions of its dependent factors.

Judge each decision by asking: *If the final report assumes the wrong branch without asking the user, how severely does the report fail?*

- "gate": **Structural failure of the report.** Assuming the wrong branch makes the primary recommendation, candidate options, or action plan unusable, infeasible, unsafe, ineligible, over hard resource/budget limits, or misaligned with the user's core objective.
- "tradeoff": **Weaker personalization, but still valid.** The core candidate set and feasibility remain sound, yet assuming the wrong branch materially degrades option ranking, key comparison criteria, or the main plan structure.
- "detail": **Minor impact on report quality.** The primary recommendation, core comparisons, and main plan stay valid; the wrong branch only affects peripheral tips, optional add-ons, background framing, or minor customization that can be omitted or briefly hedged without noticeably hurting the report.

# Guidelines
- Evaluate the **worst plausible damage to the final report** given both the listed actions and any hard constraints implied by the dependent factors (e.g., safety, health, legality, eligibility, feasibility, core goal, or hard budget/time limits).
- If a decision mixes a hard constraint with minor adjustments, classify it by its highest-consequence impact.
- Do not inflate labels: once major scope and hard constraints are settled, a round may legitimately have zero "gate" decisions.
- Preserve order. Do not generate or rewrite decisions.

# Output
Return ONLY a JSON object mapping each decision_index (zero-based, as a string) to "gate", "tradeoff", or "detail". Example format: {"0":"tradeoff","1":"gate"}. Include every supplied index exactly once.

# Examples

## Example 1 (Early round: obvious feasibility gate, hidden safety/budget gate, ranking tradeoff, and peripheral detail)
- `query`: "Help me plan a home solar-plus-battery installation."
- `decisions`:
  - `0`: **Roof and installation feasibility**
    - `actions`: `["Recommend rooftop solar installation", "Evaluate community solar subscriptions", "Include roof replacement before solar"]`
    - `factors`: `Home ownership & HOA rules (Own freely / HOA approval needed / Renting)`; `Roof remaining lifespan (Under 5 years / 5–15 years / Over 15 years)`
  - `1`: **Inverter sizing and electrical compliance**
    - `actions`: `["Size system for existing electrical panel", "Budget for main electrical panel upgrade"]`
    - `factors`: `Main electrical panel capacity & code status (Older 100A panel / Modern 200A panel / Unknown)`
  - `2`: **System sizing priority**
    - `actions`: `["Optimize for fastest financial payback", "Prioritize multi-day outage backup", "Balance bill savings and backup"]`
    - `factors`: `Primary goal (Lowest lifetime cost / Maximum outage resilience / Balanced)`
  - `3`: **Monitoring app feature highlights**
    - `actions`: `["Compare real-time energy analytics apps", "Keep monitoring summary brief"]`
    - `factors`: `Interest in smart-home tracking apps (High / Low)`

```json
{"0":"gate","1":"gate","2":"tradeoff","3":"detail"}
```

## Example 2 (Later round: zero gate decisions once major constraints are settled)

* `query`: "Design an ergonomic home-office setup for full-time remote software work."
* `decisions`:
  * `0`: **Monitor layout comparison**
    * `actions`: `["Compare single ultrawide monitors", "Compare dual 27-inch monitor arms"]`
    * `factors`: `Multitasking workflow (Side-by-side code and docs / Single focused window / Wide data tables)`
  * `1`: **Desk aesthetics and cable styling**
    * `actions`: `["Add minimalist wood-tone styling tips", "Add dark tech-style cable tips", "Focus on function only"]`
    * `factors`: `Visual style preference (Minimalist / Dark tech / No preference)`

```json
{"0":"tradeoff","1":"detail"}
```

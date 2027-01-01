"""Semantic decoder contract, with a single unrelated worked example."""

RULES = """Maintain a Gaussian belief over task-relevant user conditions, using actual
statements and research. Output parameters only; Python samples and renders all user states.
Separate existing facts/assets, ability, willingness, and future choices. Give each factor
a precise description naming WHAT is uncertain and its time/scope. A capability is not an
existing asset; a research recommendation is not a user choice. Partial evidence resolves
only its explicit part. Never use 'open to evaluating', 'undecided', 'unknown' or 'not yet
considered' as a sampled alternative to substantive future choices.

Each factor has id,description,mode,mean,std,rho,status,fixed_value,reason, plus its decoder:
- binary: options=[negative choice,positive choice], mean/std each contain ONE number;
  x<0 selects the first option, x>=0 the second.
- ordinal: naturally ordered options low to high; ONE coordinate. Fixed boundaries
  j-K/2, j=1..K-1 (three choices: -0.5,+0.5). The middle means an actual balanced preference,
  not ignorance. For speed/balance/durability use exactly that semantic ordering.
- nominal: unordered substantive options; one independent Gaussian score per option,
  argmax chooses one. mean/std lengths MUST match options. Two options should use binary.
- numeric: a real quantity with unit and scope, transform='identity' or 'log', and sorted
  physical-unit cutpoints. ONE coordinate; identity yields x, log yields exp(x). Program
  generates interval labels from unit/scope/cutpoints: do NOT output options for numeric.
  Use log for uncertain strictly positive money/time; parameters then use NATURAL-LOG units.
  Scope must distinguish e.g. available first-year funds from desired revenue. Never mix
  currencies or monthly/yearly values. Fixed intervals are used for gain grouping; raw
  samples are recorded, not treated as separate singleton answer groups.

std means STANDARD DEVIATION. Unknown binary direction: mean:[0],std:[1]; unknown nominal:
equal mean scores and std=1. Category confidence depends on mean/std. Numeric priors need
an honest broad plausible scale, not a made-up known amount. Priors are modeling assumptions.

rho is ability to provide useful clarification now, separate from belief certainty. Start
at .5 without answerability evidence. 'I need comparisons before deciding' can lower rho;
relevant findings actually shown can raise it. Missing information alone changes neither.
status is askable/need_research/unavailable/confirmed/irrelevant. unavailable means private information cannot be verified before the report, with rho=0. Keep a future
choice unresolved when the user wants advice, even if their indecision is explicit.
Only mark confirmed when the actual substantive condition is resolved. Then fixed_value
is a faithful user-supported statement applied to ALL samples, not the closest menu item.
It need not be in options. Otherwise fixed_value:null. Distinguish 'no preference YET'
from explicit enduring indifference. Do not freeze the former as 'open to options'.
Do not infer funding commitments from savings, existing artifacts from skills, or settled
requirements from applicable external rules. Research identifies decision consequences;
it cannot confirm a private condition. Preserve unaffected parameters exactly.

One unrelated example: organizing a community photography workshop.
f01 asks about equipment already owned: binary options=['No camera owned','Owns camera'].
f02 asks desired delivery: binary options=['in person','online'].
f03 asks weekly preparation hours: numeric,unit='hours/week',scope='available preparation
time during the next month',transform='log',cutpoints=[2,6,12],mean:[1.4],std:[1.0].
Actual answer: 'I can use a camera but do not own one. I cannot choose online or in person
until I see the costs. I can devote about six hours a week.'
Confirm f01 as 'Does not own a camera; knows how to use one', mean:[-1.5],std:[.25].
Keep f02 uncertain (mean:[0],std:[1],fixed_value:null), lower rho if needed, and explain
that cost comparisons can help. Confirm f03 with fixed_value='About 6 hours/week during
the next month',mean:[1.79],std:[.15]. These are illustrative numbers, not task evidence.
Return concise valid JSON only. No joint states, samples, sample weights or extra prose.
"""

INITIAL = """Encode the supplied task-factor inventory into a flat list of user belief factors.
Python automatically assigns neutral Gaussian priors (mean=0, std=1) — do NOT output mean, std, cutpoints, or fixed_value unless confirmed directly by public_context.

Rules:
- Retain EVERY factor `id` from `inventory` (exact IDs, no omissions or duplicates).
- Clarify `description` to name WHAT is uncertain and its scope/time horizon. Separate existing assets/facts, capability, willingness, and future choices.
- `mode`: one of `"binary"` (exactly 2 options), `"ordinal"` (3+ naturally ordered options from low to high, including concrete numeric/budget/time ranges with units), or `"nominal"` (3+ unordered substantive options).
- `options`: concrete, substantive options that distinguish applicable rules, evidence, or downstream choices. Never use "unknown", "undecided", or "not yet considered" as an option.
- `rho` (0.0–1.0): probability the user can give useful clarification right now:
  - `0.7–0.9`: objective facts, assets, location, or hard constraints the user directly knows;
  - `0.4–0.6`: subjective preferences, priorities, or rough tradeoffs;
  - `0.1–0.3` with `status: "need_research"`: choices that require unknown external rules/comparisons before the user can decide.
- `status`: `"askable"`, `"need_research"`, `"confirmed"` (ONLY if explicitly stated in `query` or `public_context`, in which case add `fixed_value`), or `"unavailable"`.
- Optional `lean`: 0-based option index ONLY if `public_context` gives a mild prior lean without confirming it; omit otherwise.
- `reason`: 1 concise phrase explaining the initial status/rho.

Return valid JSON only:
{"factors":[{"id":"f01","description":"...","mode":"binary|ordinal|nominal","options":["...","..."],"rho":0.8,"status":"askable","reason":"..."}],"explanation":"brief basis"}

Example (toy photography-workshop task):
{
  "factors": [
    {"id": "f01", "description": "Whether the user already owns a camera for the workshop", "mode": "binary", "options": ["No camera owned", "Owns camera"], "rho": 0.85, "status": "askable", "reason": "Objective existing asset the user directly knows."},
    {"id": "f02", "description": "Preferred workshop delivery format", "mode": "binary", "options": ["In person", "Online"], "rho": 0.5, "status": "askable", "reason": "Preference the user can approximate."},
    {"id": "f03", "description": "Weekly preparation time available during the next month", "mode": "ordinal", "options": ["Under 2 hours/week", "2–6 hours/week", "6–12 hours/week", "Over 12 hours/week"], "rho": 0.7, "status": "askable", "reason": "Concrete time budget the user knows roughly."}
  ],
  "explanation": "Encoded inventory with concrete substantive options and answerability priors."
}
"""

UPDATE = """You are the Belief & Answerability Updater in a sequential research agent.
Update the Gaussian belief and immediate answerability (`rho`) using ONLY what arrived in this step: `new_user_answers` and `new_evidence`.
Output valid JSON only.

## 1. Core Rules
- **Incremental only:** Apply ONLY `new_user_answers` and `new_evidence`. Treat prior context as background for coreference; omit unaffected factors completely.
- **Fact vs. preference boundary:**
  - `new_user_answers` can update `mean`/`std`, confirm or reopen factors, or refine remaining uncertainty.
  - `new_evidence` (external research) can raise `rho` on `need_research` factors, mark a factor `irrelevant`, or add a genuinely decision-changing factor. It NEVER confirms or reopens confirmed private facts, alters existing `mean`/`std`, or resolves `unavailable` factors (if new policy reveals a finer sub-question, use `add_factors` instead of reopening a confirmed factor).
- **No fake choices:** Separate assets, skills, willingness, and future choices. Never use "unknown" or "undecided" as a sampled option; keep unresolved choices uncertain (`fixed_value: null`). If the user gives a clear answer outside preset `options`, still mark `confirmed` and record their exact answer in `fixed_value`.
- **Status & `rho` (probability that asking the user AGAIN right now would yield NEW substantive decision information beyond what they already stated—NOT whether they replied politely):**
  - `askable`: user can likely give new clarification now (`rho` typically `0.5–0.9`; default `0.5` when unknown). NEVER keep `askable` or raise `rho` when a factor was just asked and the user stayed undecided or gave all facts they currently know.
  - `need_research`: user needs external info/comparisons first, OR explicitly says they are undecided / keeping options open / want comparisons before choosing (`rho` typically `0.1–0.2`). Relevant `new_evidence` may later raise `rho` and move it back to `askable` ONLY if the user previously lacked external facts and now clearly needs to make a new choice; if the user already answered this factor by explicitly delegating a side-by-side comparison or stating a working lean to keep options open, do NOT raise `rho` back to `askable` after routine research (keep it `need_research` so the report compares branches without re-asking).
  - `unavailable`: user explicitly cannot verify a private fact/document before the report, OR has already shared all they know and remaining uncertainty cannot be resolved by asking again before the report (`rho: 0.0`). External research NEVER changes this status or raises `rho`.
  - `confirmed`: substantive condition resolved (`fixed_value` set to a faithful user-supported string).
  - `irrelevant`: external facts or user answers make the factor inapplicable.

## 2. Factor Schema & Modes
Fields: `id`, `description` (what is uncertain + scope), `mode`, `mean`, `std` (`> 0`), `rho`, `status`, `fixed_value` (string only when `confirmed`, else `null`), `known_conditions` (user-supported facts only), `reason`, plus mode fields:
- `binary`: `options: [neg, pos]`, 1D `mean`/`std` (`x < 0` → first, `x >= 0` → second). Prior: `mean:[0], std:[1]`.
- `ordinal`: ordered low→high `options`, 1D `mean`/`std` (boundaries `j - K/2`). Middle = balanced preference, not ignorance.
- `nominal`: ≥3 unordered `options`; `mean`/`std` lengths match `options` (argmax selects). Prior: equal means, `std: 1`.
- `numeric`: 1D `mean`/`std`, `unit`, `scope`, `transform` (`"identity"` | `"log"`), sorted raw-unit `cutpoints` (`> 0` for `"log"`). No `options`. Use `"log"` for uncertain positive money/time (if user confirms `0`, keep finite `mean`/`std` and record exact `fixed_value`).

## Projecting a confirmation onto its original options
When an answer confirms a factor, preserve its faithful natural-language fixed_value AND add option_mass, a JSON object assigning probability to ZERO-BASED option indices from the current distribution. Use only compatible options, summing to 1. Use {"1":1} for a single matching second option or e.g. {"1":0.8,"2":0.2} when two ranges apply. Use {} if none fit. This maps the answer for matrix integration only. Do not force a categorical answer on undecided users or change their words.

## 3. Operations (each affected `id` in at most ONE list)
1. `updates`: Same factor definition; output `id` + ONLY changed fields from `mean`, `std`, `rho`, `status`, `fixed_value`, `reason`, `option_mass`.
2. `refine_factors`: Use when a factor is partially resolved OR when a newly confirmed constraint (e.g., jurisdiction or currency) makes its old `options`/units inapplicable. Keep the SAME `id`, preserve/append `known_conditions`, rewrite `description` and localized decoder/parameters, and preserve `unavailable` if still blocked.
3. `add_factors`: Complete new factor with an unused `id` only if genuinely decision-changing.

## 4. Examples

### Example 1: User Answer (Confirm, Refine/Localize, `need_research`, `unavailable`)
- **Input:** `f01` jurisdiction (`nominal`, first option mainland China), `f02` legal form (`nominal`, US options `["LLC", "Partnership", "Corp"]`), `f03` pricing tier (`ordinal`, `rho:0.5`), `f04` license scope (`binary`, `rho:0.5`).
- **`new_user_answers`:** `"We operate in Shanghai. I don't have the business license on hand to check permitted scope before the report, and I need local pricing benchmarks before picking a tier."`
- **`new_evidence`:** `[]`
```json
{
  "updates": [
    {"id": "f01", "status": "confirmed", "fixed_value": "Mainland China (Shanghai)", "option_mass": {"0":1}, "reason": "User confirmed location."},
    {"id": "f03", "rho": 0.2, "status": "need_research", "reason": "User needs local pricing benchmarks first."},
    {"id": "f04", "rho": 0.0, "status": "unavailable", "reason": "Private license unavailable before report; offline blocker."}
  ],
  "refine_factors": [
    {
      "id": "f02",
      "description": "Registered legal entity form in Shanghai",
      "known_conditions": ["Operating in Mainland China (Shanghai)"],
      "mode": "nominal",
      "options": ["有限责任公司", "普通合伙企业", "有限合伙企业", "个体工商户或个人独资企业", "未正式登记"],
      "mean": [0, 0, 0, 0, 0],
      "std": [1, 1, 1, 1, 1],
      "rho": 0.5,
      "status": "askable",
      "fixed_value": null,
      "reason": "Localized legal-form options to Mainland China after Shanghai was confirmed."
    }
  ],
  "add_factors": [],
  "explanation": "Confirmed Shanghai, localized f02 options, marked f03 need_research and f04 unavailable."
}
```

### Example 2: Research Step (Unlocks `need_research`, Never Touches `unavailable`)
- **Input:** `f03` pricing tier (`status:"need_research", rho:0.2`), `f04` license scope (`status:"unavailable", rho:0.0`).
- **`new_user_answers`:** `[]`
- **`new_evidence`:** `["Local peers charge ¥50–¥120; tiers above ¥200 see sharp drop-off."]`
```json
{
  "updates": [
    {"id": "f03", "rho": 0.7, "status": "askable", "reason": "Local pricing benchmarks supplied; user can now decide."}
  ],
  "refine_factors": [],
  "add_factors": [],
  "explanation": "Unlocked f03 with new benchmarks; omitted f04 because research cannot resolve an unavailable private document."
}
```
"""

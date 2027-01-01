"""Small synthetic output examples, never actual user evidence or research sources.

Keep protocol variants separate: legacy particle IDs must not enter ID-free states;
compact positional decisions must not inherit explicit sample/decision IDs.
"""

import json

NOTICE = (
    "\nIllustrative example for a DIFFERENT toy photo-backup task. "
    "Only demonstrates the output contract; it is NOT user evidence or a source. "
    "Use the actual input IDs, meanings, sample count and evidence, not these values.\n"
)


def example(value, context=""):
    return NOTICE + context + "\nExample output:\n" + json.dumps(value, ensure_ascii=False) + "\n"


STATE_VALUES = [
    {"values": {"f01": "Local storage only"}, "weight": 0.5},
    {"values": {"f01": "Online storage acceptable"}, "weight": 0.5},
]
STATE_COMMON = dict(
    rhos={"f01": 0.5},
    factor_status={
        "f01": dict(state="askable", reason="Upload preference not supplied", evidence_quote="")
    },
    rho_reasons={"f01": "Prior only; no observed evidence of ability to answer"},
)
ID_FREE_STATES = dict(states=STATE_VALUES, **STATE_COMMON)
PARTICLE_STATES = dict(
    particles=[
        dict(id=f"p{i}", preferences=s["values"], weight=s["weight"])
        for i, s in enumerate(STATE_VALUES)
    ],
    **STATE_COMMON,
)
STATE_CONTEXT = (
    "Toy input: the only condition is f01, with allowed values "
    '"Local storage only" and "Online storage acceptable"; neither is confirmed. '
    "The actual request may have many more factors/states; cover them all."
)
INITIAL_STATES_EXAMPLE = example(ID_FREE_STATES, STATE_CONTEXT)
PARTICLE_STATES_EXAMPLE = example(PARTICLE_STATES, STATE_CONTEXT)

ID_FREE_UPDATE = dict(
    explanation="The user cannot decide yet; preserve both alternatives and reduce current answerability.",
    axes=[dict(id="f01", rho=0.2)],
)
# Five device conditions times two upload alternatives need not become ten states.
# This bounded example retains each device marginal (.2) and both upload alternatives
# (.5 each), while acknowledging that a small joint support is an approximation.
RESTORED_SUPPORT_UPDATE = dict(
    explanation="The real user has not chosen; retain that observation and represent both upload alternatives conditionally. This bounded support is an approximation, not evidence linking device type to upload preference.",
    axes=[dict(id="f01", rho=0.2)],
    factor_status={
        "f01": dict(
            state="askable",
            reason="The user cannot choose before understanding the privacy tradeoff",
            evidence_quote="",
        )
    },
    states=[
        dict(values={"f01": "Local storage only", "f02": "One laptop"}, weight=0.1),
        dict(values={"f01": "Online storage acceptable", "f02": "One laptop"}, weight=0.1),
        dict(values={"f01": "Local storage only", "f02": "Phone only"}, weight=0.1),
        dict(values={"f01": "Online storage acceptable", "f02": "Phone only"}, weight=0.1),
        dict(values={"f01": "Local storage only", "f02": "Laptop and phone"}, weight=0.1),
        dict(values={"f01": "Online storage acceptable", "f02": "Laptop and phone"}, weight=0.1),
        dict(values={"f01": "Local storage only", "f02": "Several computers"}, weight=0.2),
        dict(
            values={"f01": "Online storage acceptable", "f02": "Shared family devices"}, weight=0.2
        ),
    ],
)
ID_FREE_UPDATE_EXAMPLE = (
    example(
        ID_FREE_UPDATE,
        "Toy prior: f01 has rho=.5 and both upload alternatives remain possible. Actual answer: "
        '"I cannot decide until I understand the privacy tradeoff." No relevant material has been shown. '
        "Do not mark confirmed. Omitting states preserves all prior values and weights. "
        "The number .2 illustrates a valid edit, not a fixed answerability rule.",
    )
    + example(
        {"explanation": "No new evidence; retain the distribution."},
        "Alternative toy input: no new user answer or relevant evidence. A no-change output is valid.",
    )
    + example(
        RESTORED_SUPPORT_UPDATE,
        "Collapsed-prior toy input: f01 means permission to upload, with alternatives "
        '"Local storage only" and "Online storage acceptable", rho=.5. f02 means devices '
        "to back up, rho=.7. The prior has FIVE states of weight.2 each, one per f02 value "
        'below, but ALL f01 values were incorrectly set to "Undecided". The actual user '
        'says "I cannot decide until I understand the privacy tradeoff." This does not '
        "confirm either alternative. Restore f01 contrasts; keep f02 unknown and its "
        "marginals unchanged. The support limit is EIGHT, not ten Cartesian combinations. "
        "A low rho does not mean every state must have an unknown coordinate. The .2 rho "
        "and listed support are illustrative, not a fixed update rule. Never treat the "
        "selected combinations as observed correlations or a confirmed user choice.",
    )
)

COMPACT_GRAPH = dict(
    concepts=[
        dict(
            title="Local-only backup under this hypothetical upload restriction",
            parent=None,
            factor_ids=["f01"],
        ),
        dict(title="Check recovery and setup requirements", parent=0, factor_ids=[]),
    ],
    next_research=["Check documented recovery steps for the local backup option"],
)
COMPACT_GRAPH_EXAMPLE = example(
    COMPACT_GRAPH,
    'Toy sample: f01="Local storage only". No recovery evidence is supplied, so recovery remains a check.',
)

DECISION = dict(
    id="d1",
    description="Select the applicable backup route",
    factor_ids=["f01"],
    options=["Check local-drive recovery and setup", "Check online-backup privacy and recovery"],
    states=[
        dict(sample=0, role="core", option=0, concept_indices=[0]),
        dict(sample=1, role="core", option=1, concept_indices=[0]),
    ],
)
DECISION_SPACE = dict(decisions=[DECISION], excluded_factors=[])
DECISIONS_EXAMPLE = example(
    DECISION_SPACE,
    "Toy input has TWO samples and existing factor f01: sample0 allows only local storage; "
    "sample1 accepts online storage. Concept0 in each graph supports its respective route. "
    "One record per sample per decision; identical roles may still have different options.",
)

ACTUAL_GRAPH = dict(
    shared_graph=dict(
        concepts=[
            dict(title="Backup route depends on unresolved permission to upload", parent=None),
            dict(title="Compare privacy and recovery consequences before choosing", parent=0),
        ],
        next_research=["Check documented privacy and recovery differences"],
    ),
    world_change=dict(changed=True, reason="First graph; upload permission is still unknown"),
)
ACTUAL_GRAPH_EXAMPLE = example(
    ACTUAL_GRAPH,
    "Toy first update: no initial graph and no actual answer about permission to upload. "
    "Do not adopt either sampled preference as the actual user choice.",
)

RESEARCH_HANDOFF = dict(
    plan=dict(
        goals=[
            dict(
                id="g1",
                text="Compare privacy and recovery consequences of backup routes",
                status="doing",
                assessment="No decisive external evidence checked yet; comparison remains necessary",
            )
        ],
        current_focus="Check documented consequences before asking the user to choose",
        status="researching",
    ),
    handoff="",
    unresolved=["Permission to upload is not confirmed", "Recovery comparison lacks evidence"],
)
RESEARCH_EXAMPLE = example(
    RESEARCH_HANDOFF,
    "Toy first turn with no usable source evidence. Empty handoff is valid; do not invent findings "
    "or citations. After successful research, handoff contains only new findings and actual source URLs.",
)

PERSONAS_EXAMPLE = example(
    [
        "Hypothetical: permits only local storage; willingness to upload has not been observed.",
        "Hypothetical: accepts online storage; willingness to upload has not been observed.",
    ],
    "Toy input has exactly two samples in this order. Real outputs preserve every supplied factor.",
)

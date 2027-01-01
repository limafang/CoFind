"""Consolidated, decision-grade user and task-deliverable factors."""

import json

VERSION = "consolidated-user-task.v1"

INSTRUCTION = """Identify 8–14 high-leverage user conditions that would materially change this task's research directions, evidence interpretation, or concrete recommendations.

Work from TWO complementary perspectives so nothing critical is missed and nothing trivial is fragmented:
1. **Task deliverables & hard constraints**: Cover EVERY distinct deliverable or domain explicitly requested in the query (e.g., location/jurisdiction and language/market access, total budget and scope, timeline/feasibility gates, plus the controlling user condition for each separate sub-topic requested in the task — never leave a requested deliverable uncovered).
2. **The user behind the task**: Capture the user's real-world context that shapes what advice is practical and tailored — their existing habits/routine/schedule windows, living or working environment, relevant prior experience/assets/constraints, and domain familiarity or risk/effort tradeoff priorities.

Consolidation & quality rules:
- **Aim for 8–14 consolidated factors (avoid 25+ micro-fragments).** Combine tightly coupled sub-details into one clear decision-grade condition rather than splitting minor administrative variations into separate factors. Only include a condition if different values genuinely change what to research, which options are feasible, or how the final plan should be structured.
- **Concrete, mutually distinct values (2–5 substantive options per factor).** Avoid generic placeholders like "unknown", "undecided", or false either/or traps when coexisting combinations are realistic.
- **Facts stay unassumed:** Never infer location, habits, budget, health/safety constraints, or possessions from occupation or query language. Keep missing facts hypothetical.
- Do not rank what to ask now; the downstream decision policy handles timing and selection.

Return JSON only: {"factors":[{"description":"...","values":["...","..."]}]}.
Use plain-language descriptions and nonempty strings. No IDs, questions, dependency mappings, explanations, or extra fields.
"""

EXAMPLE_OUTPUT = {
    "factors": [
        {
            "description": "Local region and climate affecting aquarium water chemistry, ambient temperature, and store/species availability",
            "values": [
                "Temperate/cool climate",
                "Warm/humid climate",
                "Dry or extreme seasonal temperatures",
                "Cold winter with indoor heating",
            ],
        },
        {
            "description": "Total startup and first-year budget (tank, lighting, filtration, plants, and livestock combined)",
            "values": ["Under $150", "$150–$400", "$400–$800", "Over $800"],
        },
        {
            "description": "Available home space, floor/desk load limit, and household constraints (such as pets, children, or landlord limits)",
            "values": [
                "Small desk space only (<20L)",
                "Medium shelf/stand space (20–80L)",
                "Dedicated floor space (80L+)",
                "Restricted by pets, children, or lease rules",
            ],
        },
        {
            "description": "Prior experience and technical familiarity with aquarium cycling, water chemistry, and plant care",
            "values": [
                "Complete beginner",
                "Basic pet-fish experience only",
                "Familiar with water testing and maintenance",
                "Experienced hobbyist",
            ],
        },
        {
            "description": "Realistic weekly maintenance time and routine schedule (including frequent travel away from home)",
            "values": [
                "Under 30 min/week or frequent multi-day travel",
                "30–60 min/week on a regular schedule",
                "1–2 hours/week",
                "Flexible time for active tinkering",
            ],
        },
        {
            "description": "Current equipment or supplies already owned",
            "values": [
                "Starting completely from scratch",
                "Already owns a tank or basic filter/light",
                "Has full starter kit needing upgrade",
            ],
        },
        {
            "description": "Primary goal and visual/livestock priority for the setup",
            "values": [
                "Low-maintenance hardy plants and fish",
                "Lush aquascape priority (willing to manage lighting/CO2)",
                "Specific fish or shrimp centerpiece priority",
                "Balanced beginner community tank",
            ],
        },
        {
            "description": "Tolerance for equipment complexity, noise, and ongoing tinkering versus plug-and-play simplicity",
            "values": [
                "Strictly simple and quiet (bedroom/office)",
                "Moderate setup okay if reliable",
                "Enjoys tuning equipment and parameters",
            ],
        },
        {
            "description": "Preferred sourcing channel and learning support style",
            "values": [
                "Local specialty shop with in-person guidance",
                "Mainly online ordering and step-by-step guides",
                "Mix of local livestock and online gear",
            ],
        },
    ]
}

EXAMPLE = (
    """
Illustrative example for a DIFFERENT task: "Help me set up a beginner freshwater planted aquarium at home, including equipment, plant and fish choices, cycling steps, and a maintenance plan." Only "I work full-time in an apartment" is known.
Example output:
"""
    + json.dumps(EXAMPLE_OUTPUT, ensure_ascii=False, indent=1)
    + """
Notice how this stays compact (9 factors) while covering BOTH every task deliverable (equipment, plants/fish, water/climate, maintenance) AND the user's real environment, prior familiarity, schedule/travel, and simplicity tradeoff. Do not copy its domain, values, or exact count — generate 8–14 consolidated factors justified by the actual task.
Actual input:
"""
)

PROMPT = INSTRUCTION + EXAMPLE

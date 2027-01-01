"""Validated fast-coupled effort profile; representations and decisions are unchanged."""

FAST_COUPLED_ACTIONS = (
    "user.reestimate",
    "plan_graph.update",
    "plan_graph.draw",
    "plan_graph.decisions",
    "user.question.compose",
    "plan_graph.rule_schema_repair",
)
REPORT_ACTIONS = ("report.archive_write", "report.synthesize")


def report_action_efforts(report_effort="high"):
    if report_effort not in ("low", "high", "max"):
        raise ValueError("report_effort must be low, high or max")
    return dict.fromkeys(REPORT_ACTIONS, report_effort)


def decision_action_efforts(decision_effort="none"):
    if decision_effort not in ("none", "low", "high", "max"):
        raise ValueError("decision_effort must be none, low, high or max")
    repair_effort = "low" if decision_effort in ("high", "max") else decision_effort
    return {"plan_graph.decisions": decision_effort, "plan_graph.rule_schema_repair": repair_effort}


def coupled_action_efforts(internal_effort="none", report_effort=None, decision_effort="none"):
    """Set effort for inventory, encoding, and plan review independently."""
    if internal_effort not in ("none", "low"):
        raise ValueError("internal_effort must be none or low")
    efforts = dict.fromkeys(FAST_COUPLED_ACTIONS, internal_effort)
    efforts.update(
        {"user.factor_dependencies": "low", "user.initialize_factors": "none", "plan.sync": "low"}
    )
    if decision_effort is not None:
        efforts.update(decision_action_efforts(decision_effort))
    if report_effort is not None:
        efforts.update(report_action_efforts(report_effort))
    return efforts

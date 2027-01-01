"""Auditable answer effort units for one natural utterance, not factor-count fees."""

import math

INSTRUCTION = """Generate a MIXED candidate pool: include a useful simple question
(one answer unit) and a coherent expansion of that question (multiple answer units)
when justified by unresolved decisions. Another useful simple/combined alternative may
fill the third slot. Don't invent a combination or a question to fill a slot. Questions
compete, they are not all asked. Do not try to force either kind to win.
Build a MINIMAL meaningful expansion: preserve the base request, add one relevant
independently answerable request. Don't jump from the short base to a whole background
questionnaire. The third candidate may explore a different short request or scope.

Add answer_units:[{clause:verbatim substring of question,axis_ids:[requested factor IDs]}]
to each issue. An answer unit is one independently answerable request. Several related
factors may share ONE unit if one natural answer supplies them, e.g. timing/use of the
same funds. Independently answering jurisdiction, account eligibility and a hedging
preference requires separate units; sharing a sentence is insufficient. Cover every
requested factor exactly once across units. No factor-count cap; don't pack a full
inventory into a question. Generate a compact base and only relevant extra requests.
Emotional willingness to bear losses and financial capacity to absorb them are TWO
independent requests, even if both concern risk and appear in one sentence. Each unit
must be answerable without supplying the answer to any other independent request.
Keep units honest: don't combine unrelated replies to reduce price. The program charges
the supplied one-unit cost plus extra_unit_cost for each additional unit. Don't output
numeric costs. Same primary-axis rho and frozen decision geometry for all candidates.
Outcomes must preserve residual differences not answered; never assume that answering
one factor reveals another because only a few joint states were sampled.
"""


def answer_unit_count(row):
    units = row.get("answer_units")
    if not isinstance(units, list) or not units:
        raise ValueError("candidate needs explicit answer units")
    axes = row.get("axis_ids", [row["axis_id"]])
    covered = []
    for unit in units:
        clause, ids = unit.get("clause"), unit.get("axis_ids")
        if (
            not isinstance(clause, str)
            or not clause.strip()
            or clause not in row["question"]
            or not isinstance(ids, list)
            or not ids
            or not set(ids) <= set(axes)
        ):
            raise ValueError("answer unit needs a real asking clause and requested factors")
        covered.extend(ids)
    if len(set(covered)) != len(covered) or set(covered) != set(axes):
        raise ValueError("answer units must cover every requested factor exactly once")
    return len(units)


def unit_cost(count, one_unit_cost=0.02, extra_unit_cost=0.01):
    if (
        type(count) is not int
        or count < 1
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in (one_unit_cost, extra_unit_cost)
        )
    ):
        raise ValueError("invalid answer-unit cost")
    return one_unit_cost + (count - 1) * extra_unit_cost

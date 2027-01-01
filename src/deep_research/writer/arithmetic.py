"""Recompute explicit sums as printed. No inference about unstated costs."""

from decimal import Decimal
import re

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CURRENCY = r"(?:[$€£¥₹₩]|USD|EUR|GBP|JPY|CNY|INR|CAD|AUD)"
_UNIT = r"(?:kg|mg|g|km|cm|mm|m|hours?|minutes?|days?|kWh|Wh|mL|L)"
_RANGE = rf"(?P<lo>{_NUMBER})(?:\s*[-–—至]\s*(?P<second>{_CURRENCY})?\s*(?P<hi>{_NUMBER}))?"
_AMOUNT = re.compile(rf"(?P<currency>{_CURRENCY})?\s*{_RANGE}\s*(?P<unit>{_UNIT})?")
_LABEL = re.compile(rf"(?P<label>[^=+*/%$€£¥₹₩]+?)\s+[~≈]?(?={_CURRENCY})")
_MARKUP = re.compile(r"\*\*|\[\[S\d+\]\]")


def _amount(text, allow_label):
    text = text.strip().lstrip("~≈").strip()
    if allow_label and (label := _LABEL.match(text)):
        if re.search(rf"{_CURRENCY}|[×−]|\d\s*[xX-]\s*$", label["label"]):
            return
        text = text[label.end() :]
    match = _AMOUNT.fullmatch(text)
    if not match:
        return
    currency, unit = match["currency"], match["unit"]
    if currency and unit or match["second"] and match["second"] != currency:
        return
    bounds = tuple(Decimal(x.replace(",", "")) for x in (match["lo"], match["hi"] or match["lo"]))
    if bounds[0] <= bounds[1]:
        return currency or unit, bounds


def arithmetic_checks(markdown):
    """Accept standalone equations and adjacent expression/total table cells."""
    rows = []
    for line in markdown.splitlines():
        if "+" not in line:
            continue
        cells = _MARKUP.sub("", line).strip().strip("|").split("|")
        for i, cell in enumerate(cells):
            if "+" not in cell:
                continue
            expression, eq, rhs = cell.partition("=")
            if not eq:
                if i + 1 >= len(cells):
                    continue
                rhs = cells[i + 1]
            total = _amount(rhs, False)
            if not total or not eq and not total[0]:
                continue
            unit, stated = total
            operands = [_amount(x, True) for x in expression.split("+")]
            if not all(x and x[0] == unit for x in operands):
                continue
            if not unit and re.search("[-–—至]", cell):
                continue
            sums = [sum(x[1][k] for x in operands) for k in (0, 1)]
            rows.append(
                dict(
                    expression=expression.strip(),
                    unit=unit,
                    sum_range=list(map(str, sums)),
                    stated_range=list(map(str, stated)),
                )
            )
    return rows

"""Finite/probability scalar validation; no inference policy."""

import math


def finite(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def probability(value: float) -> float:
    value = finite(value)
    if not 0 <= value <= 1:
        raise ValueError("expected a probability in [0, 1]")
    return value

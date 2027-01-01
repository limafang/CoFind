"""Algorithm budgets, independent of model provider configuration."""

from dataclasses import dataclass

from .inference.convergence import STOPPING_RULES


@dataclass(frozen=True)
class WorkflowConfig:
    max_rounds: int = 8
    stable_rounds: int = 2
    user_claim_limit: int = 24
    # The E step owns the view, so it must judge the whole corpus, not just a recent slice.
    # `user_claim_limit` is kept for the legacy four-symbol path and for tests.
    e_step_all_claims: bool = True
    # User-side convergence: if the unresolved intent no longer changes the structure,
    # further clarification cannot change the view. Measured on the E step's dispersion.
    convergence_dispersion: float = 0.05
    # Joint convergence: how many consecutive rounds must leave both the narrative and the
    # user-side estimate untouched. `stopping_rule` picks which rule decides, which makes the
    # one-sided rules available as ablations instead of a code edit.
    convergence_rounds: int = 2
    stopping_rule: str = "joint"

    def __post_init__(self):
        for value in (
            self.max_rounds,
            self.stable_rounds,
            self.user_claim_limit,
            self.convergence_rounds,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("workflow budgets must be positive integers")
        if self.stopping_rule not in STOPPING_RULES:
            raise ValueError(f"stopping_rule must be one of {STOPPING_RULES}")

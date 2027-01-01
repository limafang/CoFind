"""User session state; belief serialization retains its historical observation facade."""

from __future__ import annotations
from dataclasses import dataclass, field
from ..belief.state import UserBelief


@dataclass
class UserState:
    belief: UserBelief | None = None
    explicit_context: str = ""
    shown_ids: set[str] = field(default_factory=set)
    last_assessment: object = None
    last_induction: object = None
    branch_support: dict = field(default_factory=dict)
    previous_branch_support: dict = field(default_factory=dict)
    query: str = ""
